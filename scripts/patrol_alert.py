"""WS5 pedestrian warning. Reads observations and yield decisions only."""
from datetime import datetime, timezone
from functools import lru_cache
import json
from math import cos, sin
from time import monotonic

import numpy as np
import cv2

from patrol_limits import ALERT_COOLDOWN_S, ALERT_HOLD_S, GRID_TIMEOUT_S, SUDDEN_HINT_MAX_S
from vision_lab.perception_geometry import CameraModel, _crosswalk_grid


def seen_at():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


class SurveyRoad:
    """Read the road under an occluded pedestrian from our localization survey."""
    def __init__(self, landmarks):
        self.data = landmarks.data
        self.poses = landmarks.v[:, 1:4]
        self.c = np.cos(self.poses[:, 2])
        self.s = np.sin(self.poses[:, 2])
        camera = CameraModel(320., 320., 320., 240., 640, 480, 1.525, np.deg2rad(5), 1.4)
        self.distances, self.u, self.v = _crosswalk_grid(camera)

    @lru_cache(maxsize=32)
    def patch(self, i):
        lo, hi = self.data["idx"][i:i+2, 1]
        image = cv2.imdecode(self.data["images"][lo:hi], cv2.IMREAD_GRAYSCALE)
        if image is None or image.shape != (480, 640):
            return None
        return cv2.remap(image, self.u, self.v, cv2.INTER_LINEAR)

    @lru_cache(maxsize=64)
    def zone(self, x, y, yaw):
        # Compare the same point on the lane in distinct approach images.
        dx, dy = x-self.poses[:, 0], y-self.poses[:, 1]
        forward = dx*self.c + dy*self.s - 1.25
        side = dy*self.c - dx*self.s
        ids = np.flatnonzero((forward >= 4.) & (forward <= 14.) & (abs(side) <= 1.)
                             & (np.cos(self.poses[:, 2]-yaw) > .97))
        if len(ids) < 3:
            return "unknown"
        # Bound the work on the control callback, even near long stops.
        ids = ids[np.argsort(forward[ids])]
        ids = np.unique(ids[np.linspace(0, len(ids)-1, min(5, len(ids)), dtype=int)])
        marked = plain = 0
        for i in ids:
            patch = self.patch(int(i))
            if patch is None:
                continue
            rows = patch[abs(self.distances-forward[i]) <= 1.]
            base = np.partition(rows, 18, axis=1)[:, 18].astype(np.int16)
            bright = rows > np.clip(base[:, None]+32, 55, 175)
            # Require two parallel painted stripes in several adjacent rows.
            striped = 0
            for row in bright:
                edges = np.flatnonzero(np.diff(np.r_[False, row, False]))
                a, b = edges[::2], edges[1::2]
                widths = (b-a)*.05
                centres = (a+b)[(widths >= .22) & (widths <= .75)]*.025
                gaps = np.diff(centres)
                striped += int(np.any((gaps >= .68) & (gaps <= 1.29)))
            centre = rows[:, 17:56]
            if striped >= 4:
                marked += 1
            elif (not striped and ((centre >= 32) & (centre <= 158)).mean() >= .85
                  and bright[:, 17:56].mean() < .06):
                plain += 1
        if marked >= 2:
            return "marked"
        return "plain" if not marked and plain >= 3 and plain >= .75*len(ids) else "unknown"

    def at(self, route, station):
        # station is the rear-axle drive index in metres at bumper contact.
        if not route[0, 0] <= station <= route[-1, 0]:
            return "unknown"
        k = min(len(route)-1, np.searchsorted(route[:, 0], round(station*2)/2))
        x, y, yaw = route[k, 1:4]
        return self.zone(x+3.30*cos(yaw), y+3.30*sin(yaw), yaw)


def crossing_zone(surface, band, walk, track, route, index, rear, survey=None):
    """Classify pavement at the measured pedestrian, not the whole slowdown area."""
    _, station, side, _ = track[-1]
    k = min(len(route)-1, max(index, int(np.searchsorted(route[:, 0], station))))
    angle = route[k, 3]
    dx, dy = route[k, 1:3] - rear[:2]
    # The depth tracker measures station at front bumper contact, rear axle
    # to bumper = 3.30 m. The projected image grid starts at vehicle centre.
    dx += 3.30*cos(angle)-side*sin(angle)
    dy += 3.30*sin(angle)+side*cos(angle)
    forward = dx*cos(rear[2])+dy*sin(rear[2])-1.25
    left = dy*cos(rear[2])-dx*sin(rear[2])
    if abs(left) > 1.65 or cos(angle-rear[2]) < .97 or not 4. <= forward <= 16.:
        return "unknown"
    if band and band[0]-1. <= forward <= band[1]+1.:
        return "marked"
    reference = survey.at(route, station) if survey is not None else "unknown"
    if reference == "marked":
        return "marked"
    # Do not infer a violation from an occluded or partially visible stripe.
    if walk.start is not None and walk.start-2.5 <= station <= walk.end:
        return "near_marking"
    if reference == "plain":
        return "plain"
    if not surface or "plain" not in surface:
        return "unknown"
    rows = surface["plain"][abs(surface["forward"]-forward) <= 1.]
    return "plain" if len(rows) >= 7 and rows.all() else "unknown"


def yielding_to(ctrl, station):
    """Check the preceding control decision; never write a motion command."""
    return bool(ctrl and ctrl.observed and ctrl.yielding and ctrl.last_zero
                and ctrl.state in ("BRAKE", "HOLD") and ctrl.contact is not None
                and abs(ctrl.contact-station) <= 1.0)


class PedestrianAlert:
    """Track one priority pedestrian, using only real, distinct exposures."""
    def __init__(self):
        self.last_stamp = -1
        self.cool_until = 0.
        self.event = 0
        self.record = None
        self._reset()

    def _reset(self):
        self.track = self.yolo = self.since = None
        self.photos = self.plain = 0
        self.entered = self.marked = self.near_marking = self.active = self.sudden = False
        self.record = None

    def clear(self, now, reason):
        packet = self.record
        if self.active:
            self.cool_until = now+ALERT_COOLDOWN_S
        self._reset()
        if packet:
            return dict(packet, monotonic=now, seen_at=seen_at(), state="clear", reason=reason)

    def update(self, stamp, now, station, target, hint_stamp, zone, braking, *, sudden=False):
        if stamp <= self.last_stamp:
            return None
        late = (stamp-self.last_stamp)*1e-9 > GRID_TIMEOUT_S
        self.last_stamp = stamp
        if not target:
            return self.clear(now, "no_target")
        track, known, moving = target
        _, s, y, _ = track[-1]
        gap = s-station
        if not (0. <= gap <= 15. and abs(y) <= 1.25):
            return self.clear(now, "outside_path")
        if late or track is not self.track:
            ended = self.clear(now, "new_track" if not late else "expired")
            self.track = track
            if ended:
                return ended
        rapid = bool(sudden and known and hint_stamp and
                     0 <= stamp-hint_stamp <= SUDDEN_HINT_MAX_S*1e9)
        if known and hint_stamp and 0 <= stamp-hint_stamp <= 250_000_000:
            if self.yolo is None or hint_stamp > self.yolo:
                if self.yolo is not None and hint_stamp-self.yolo > 400_000_000:
                    self.photos = 0
                self.photos += 1
                self.yolo = hint_stamp
        if self.yolo is None or not 0 <= stamp-self.yolo <= 250_000_000:
            return self.clear(now, "person_lost")

        # A stationary person or someone moving out of the path is not
        # evidence of entry. Remember a real crossing while the person pauses.
        y0 = track[0][2]
        if rapid or (moving and abs(y0) >= .55 and (y-y0)*y0 < 0):
            self.entered = True
        self.marked |= zone == "marked"
        self.near_marking |= zone == "near_marking"
        self.plain = self.plain+1 if zone == "plain" else 0
        if not self.entered:
            return None
        # Confirmed lateral entry and positive pavement evidence can open a
        # report before the usual brake timer. A lone sudden sighting cannot.
        outside = (not self.marked and not self.near_marking and
                   self.plain >= 3 and self.photos >= 2)
        if braking:
            if self.since is None:
                self.since = stamp
        else:
            self.since = None
            # Send one correction under the same event ID if paint becomes
            # visible just as braking ends. The journal ignores clear packets.
            correcting = (self.marked and self.record is not None and
                          self.record["context"] == "possible_jaywalk")
            if self.active and not (rapid or self.sudden or outside or correcting):
                return self.clear(now, "brake_ended")
        # The selected emergency crossing and its alert use the same grid.
        # Do not wait for an acknowledgement from the next control tick.
        if now < self.cool_until or (self.photos < 2 and not (rapid or self.sudden)):
            return None
        if not self.record:
            self.event += 1
        self.sudden |= rapid
        if outside or self.sudden or (self.since is not None and (stamp-self.since)*1e-9 >= ALERT_HOLD_S):
            self.active = True
        # Normal crossing and uncertain pavement can still present danger.
        context = ("crosswalk" if self.marked else
                   "possible_jaywalk" if outside else "unknown")
        self.record = dict(event=self.event, state="active" if self.active else "watch",
                           context=context, sudden=self.sudden, seen_at=seen_at(),
                           stamp_ns=int(stamp), monotonic=now,
                           person_stamp_ns=int(self.yolo), station_m=round(float(s), 3),
                           side_m=round(float(y), 3), gap_m=round(float(gap), 3),
                           brake_s=round((stamp-self.since)*1e-9, 3) if self.since else 0.)
        return self.record


class WarningOutput:
    """Send the same short-lived status to the viewer and host-side siren."""
    def __init__(self, node, trial):
        from std_msgs.msg import String
        self.message = String
        self.publisher = node.create_publisher(String, "/ws5_view/patrol_alert", 1)
        self.logic = PedestrianAlert()
        # The driver constructs PatrolDepth before loading its VisualMap.
        self.survey = None
        self.file = None
        self.node = node
        try:
            self.file = (trial/"alerts.jsonl").open("x", buffering=1)
        except OSError as exc:
            node.get_logger().warn(f"Alarm log/audio disabled: {exc}")

    def write(self, packet):
        if packet is None:
            return
        value = json.dumps(packet, allow_nan=False)
        if self.publisher is not None:
            try:
                self.publisher.publish(self.message(data=value))
            except RuntimeError as exc:
                self.node.get_logger().warn(f"Warning overlay disabled: {exc}")
                self.publisher = None
        if self.file:
            try:
                self.file.write(value+"\n")
            except OSError as exc:
                self.node.get_logger().warn(f"Alarm log/audio disabled: {exc}")
                self.file = None

    def observe(self, stamp, station, walk, hint_stamp, surface, band, route, index, rear, yielding,
                *, sudden=False):
        target = walk.target if yielding else None
        zone = "unknown"
        braking = False
        if target:
            track = target[0]
            if self.survey is None and getattr(self.node, "landmarks", None) is not None:
                self.survey = SurveyRoad(self.node.landmarks)
            if sudden and track is not self.logic.track and self.logic.record:
                self.write(self.logic.clear(monotonic(), "new_track"))
            zone = crossing_zone(surface, band, walk, track, route, index, rear, self.survey)
            braking = yielding_to(self.node.obstacle_stop, track[-1][1])
        self.write(self.logic.update(stamp, monotonic(), station, target, hint_stamp, zone, braking,
                                     sudden=sudden))

    def close(self):
        self.write(self.logic.clear(monotonic(), "shutdown"))
        if self.file:
            self.file.close()


def beacon(shapes, header, lifetime, centre, packet):
    """Flash amber above the vehicle on the existing RViz obstacle display."""
    from visualization_msgs.msg import Marker
    lamp = Marker(header=header, ns="patrol_alert", id=0, type=Marker.SPHERE)
    lamp.pose.orientation.w = 1.
    lamp.lifetime = lifetime
    if packet and packet["state"] == "active":
        lamp.pose.position.x, lamp.pose.position.y = map(float, centre)
        lamp.pose.position.z = 2.15
        lamp.scale.x = lamp.scale.y = 1.55
        lamp.scale.z = .45
        lamp.color.r, lamp.color.g, lamp.color.b = 1., .55, .02
        lamp.color.a = 1. if int(packet["monotonic"]*4) % 2 else .25
    else:
        lamp.action = Marker.DELETE
    shapes.markers.append(lamp)


def paint_alert(frame, packet, now):
    """Draw above the road status bars and below the detector captions."""
    if not isinstance(packet, dict) or packet.get("state") not in ("watch", "active"):
        return
    if (type(packet.get("monotonic")) not in (float, int)
            or type(packet.get("gap_m")) not in (float, int)
            or packet.get("context") not in ("possible_jaywalk", "crosswalk", "unknown")
            or not 0 <= now-packet["monotonic"] <= GRID_TIMEOUT_S):
        return
    import cv2
    active = packet["state"] == "active"
    title = {"possible_jaywalk": "POSSIBLE JAYWALK", "crosswalk": "CROSSWALK",
             "unknown": "PEDESTRIAN"}[packet["context"]]
    light = (12, 176, 255) if active and int(now*4) % 2 else (47, 66, 95)
    cv2.rectangle(frame, (0, 368), (639, 399), (28, 25, 23), -1)
    cv2.circle(frame, (19, 384), 9, light, -1, cv2.LINE_AA)
    state = "SUDDEN" if active and packet.get("sudden") else "WARNING" if active else "WATCH"
    cv2.putText(frame, f"{state}   {title}   {packet['gap_m']:.1f} m",
                (40, 390), cv2.FONT_HERSHEY_SIMPLEX, .60,
                (42, 205, 255) if active else (240, 229, 192), 2, cv2.LINE_AA)
