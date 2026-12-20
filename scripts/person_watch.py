"""WS5 pedestrian relevance from synchronized RGB-D and the driven route."""
import time

import cv2
import numpy as np

from obstacle_motion import sedan_returns
from obstacle_map import HALF_LENGTH, HALF_WIDTH, LOOKAHEAD_M, REAR_TO_CENTRE
from patrol_depth import MAX_SKEW_NS, VIEWS, box_depth, camera_model, transform
from vision_lab.perception import _load_yolo, _nested_lamp


MIN_CONFIDENCE = .25
SIDE_CONFIDENCE = .50
MIN_SIZE = 16
PERSON_MARGIN_M = .375  # Same 1.25 m half-corridor as the WS5 depth crossing tracker.
MAX_SIDE_M = 4.3
FORECAST_S = 2.
TRACK_GAP_S = .4
TRACK_WINDOW_S = .65
MAX_WALK_MPS = 4.5
MAX_CENTRE_HEIGHT_M = 2.35  # Reject overhead signs and lamps, even without a light detection.
SIDE_GAP_M = .75


def person_boxes(rows, width, height):
    """Convert native YOLO xyxy, confidence, class rows to drawable boxes."""
    boxes = []
    for row in rows:
        if len(row) != 6 or not np.isfinite(row).all():
            continue
        x, y, right, bottom, confidence, label = row
        if label != 0 or not MIN_CONFIDENCE <= confidence <= 1:
            continue
        x, right = max(0, x), min(width, right)
        y, bottom = max(0, y), min(height, bottom)
        if max(right - x, bottom - y) < MIN_SIZE:
            continue
        bounds = [int(round(v)) for v in (x, y, right, bottom)]
        if bounds[0] < bounds[2] and bounds[1] < bounds[3]:
            boxes.append(dict(box=bounds, confidence=round(float(confidence), 4)))
    return boxes


def near_ground(box):
    """Reject horizon-sized details outside the forward measurement corridor."""
    # Fixed native front intrinsics are also checked against CameraInfo at runtime.
    cam = camera_model("front", (320., 320., 320., 240.))
    zmax = LOOKAHEAD_M+HALF_LENGTH-cam.camera_x_m+.35
    # Even at the far edge the feet should reach within 0.50 m of the
    # estimated road. Leave the full-frame detector unchanged on steep hills.
    slope = np.sin(cam.pitch_rad) + (box[3]-cam.cy)/cam.fy*np.cos(cam.pitch_rad)
    return cam.height_m-zmax*slope <= .50


def overlaps(first, second):
    """Reject duplicate representations of a person in the same RGB exposure."""
    a, b, c, d = first
    e, f, g, h = second
    common = max(0, min(c, g)-max(a, e)) * max(0, min(d, h)-max(b, f))
    return common >= .5*min((c-a)*(d-b), (g-e)*(h-f))


def route_sweep(route, station, pose):
    """Oriented body rectangles from the exposure pose through the next 15 m."""
    i = int(np.searchsorted(route[:, 4], station))
    if i >= len(route) or abs(route[i, 4] - station) > .11:
        return None
    end = np.searchsorted(route[:, 0], route[i, 0] + LOOKAHEAD_M, side="right")
    segment = route[i:end]
    rear = np.vstack((pose, segment[:, 1:4]))
    axis = np.column_stack((np.cos(rear[:, 2]), np.sin(rear[:, 2])))
    normal = np.column_stack((-axis[:, 1], axis[:, 0]))
    return rear[:, :2] + REAR_TO_CENTRE * axis, axis, normal, np.r_[0., segment[:, 0]-route[i, 0]]


def person_point(sample, camera):
    """Optical Z is neither bumper distance nor horizontal distance along a bend."""
    u, v = sample["uv"]
    z = sample["z_m"]
    up = (camera.cy - v) * z / camera.fy
    c, s = np.cos(camera.pitch_rad), np.sin(camera.pitch_rad)
    ahead, left = c*z + s*up, (camera.cx-u)*z/camera.fx
    cy, sy = np.cos(camera.yaw_rad), np.sin(camera.yaw_rad)
    xy = np.array([camera.camera_x_m + cy*ahead - sy*left,
                   camera.camera_y_m + sy*ahead + cy*left])
    return xy, camera.height_m - s*z + c*up


def small_torso_depth(depth, box, sample):
    """Recover a narrow detection only when the mixed centre includes the torso."""
    x0, y0, x1, y1 = box
    if (sample["reasons"] != ["mixed"] or not 4 <= x1-x0 <= 18
            or not 18 <= y1-y0 <= 48 or 2*(x1-x0) > y1-y0):
        return sample
    u, v = sample["uv"]
    centre = depth[v-1:v+2, u-1:u+2].astype(float)/1000.
    # A single patch on one side may belong to the car. Keep both halves of
    # the body and two central pixels at the nearer, independently measured Z.
    step = max(3, (y1-y0)//6)
    rows = []
    for offset in (-2, -1, 1, 2):
        row = v+offset*step
        patch = box_depth(depth, (u, row, u, row))
        if not patch["reasons"] and patch["z_m"] >= .35:
            rows.append((offset, patch["z_m"]))
    for z in sorted(value for _, value in rows):
        support = [(i, d) for i, d in rows if abs(d-z) <= .20]
        if len(support) < 3 or support[0][0] >= 0 or support[-1][0] <= 0:
            continue
        median = float(np.median([d for _, d in support]))
        if (np.count_nonzero(abs(centre-median) <= .20) >= 2
                and not np.any((centre > 0) & (centre < median-.25))):
            return dict(reasons=[], uv=[u, v], z_m=median, torso=True)
    return sample


def side_depth(depth, box):
    """A cropped torso may have background at its box centre. Require two stable patches."""
    x0, y0, x1, y1 = box
    patches = []
    for u in np.linspace(x0, x1, 5, dtype=int)[1:-1]:
        for v in np.linspace(y0, y1, 5, dtype=int)[1:-1]:
            patch = box_depth(depth, (u, v, u, v))
            if not patch["reasons"] and patch["z_m"] >= .35:
                patches.append(patch)
    for p in sorted(patches, key=lambda a: a["z_m"]):
        support = [q for q in patches if abs(q["z_m"]-p["z_m"]) <= .25]
        if len({tuple(q["uv"]) for q in support}) >= 2:
            return dict(reasons=[], z_m=float(np.median([q["z_m"] for q in support])),
                        uv=np.median([q["uv"] for q in support], axis=0))
    return dict(reasons=["missing"])


def path_relation(point, track, sweep):
    """Require a current body overlap or observed motion into a future body position."""
    centres, axis, normal, travel = sweep
    delta = point - centres
    along = np.sum(delta * axis, axis=1)
    side = np.sum(delta * normal, axis=1)
    width = HALF_WIDTH + PERSON_MARGIN_M
    beside = abs(along) <= HALF_LENGTH
    hits = np.flatnonzero(beside & (abs(side) <= width))
    if len(hits):
        i = hits[0]
        return dict(role="in_path", side_m=round(float(side[i]), 3),
                    path_m=round(float(travel[i]), 3))
    if beside[0] and abs(side[0]) <= HALF_WIDTH + SIDE_GAP_M:
        return dict(role="near_side", side_m=round(float(side[0]), 3), path_m=0.,
                    side_gap_m=round(float(abs(side[0])-HALF_WIDTH), 3))
    if len(track) < 3:
        return None
    start, origin, rear = track[0]
    stamp, _, current = track[-1]
    dt = (stamp - start) * 1e-9
    if dt < .19:
        return None
    velocity = (point-origin) / dt
    if np.linalg.norm(velocity) > MAX_WALK_MPS:
        return None
    # All samples are in the same map frame. A passing car turning its camera
    # toward someone standing still must not make that person appear to enter.
    lateral = normal @ velocity
    inward = ((abs(side) <= MAX_SIDE_M) & (side*lateral < 0)
              & (abs(lateral) >= .55) & (abs(lateral)*dt >= .24))
    if not inward.any():
        return None
    times = np.arange(.1, FORECAST_S+.01, .1)[:, None]
    forward = along + times * (axis @ velocity)
    across = side + times * lateral
    speed = np.linalg.norm(current-rear) / dt
    # Allow a person to reach the lane before us, but not after we have passed.
    possible = (inward & (abs(across) <= width) & (abs(forward) <= HALF_LENGTH)
                & (speed*times <= travel + forward + HALF_LENGTH))
    rows, columns = np.nonzero(possible)
    if not len(rows):
        return None
    i = columns[0]
    return dict(role="entering", side_m=round(float(side[i]), 3),
                path_m=round(float(travel[i]), 3), entry_s=round(float(times[rows[0], 0]), 2))


def pair_tracks(previous, stamp, points, rear):
    """One-to-one nearest matches in metres. Missing observations break a track."""
    choices = []
    for i, track in enumerate(previous):
        when, old, _ = track[-1]
        dt = (stamp - when)*1e-9
        if 0 < dt <= TRACK_GAP_S:
            for j, point in enumerate(points):
                distance = np.linalg.norm(point-old)
                if distance <= .20 + MAX_WALK_MPS*dt:
                    choices.append((distance, i, j))
    tracks, used = [[] for _ in points], set()
    for _, i, j in sorted(choices):
        if i not in used and not tracks[j]:
            tracks[j] = [obs for obs in previous[i] if (stamp-obs[0])*1e-9 <= TRACK_WINDOW_S]
            used.add(i)
    for track, point in zip(tracks, points):
        track.append((stamp, point, rear))
    return tracks


class PersonWatch:
    def __init__(self, weights, device, reference=None, side_weights=None):
        self.reference = reference
        self.tracks = []
        self.last_stamp = -1
        self.model = _load_yolo(weights)
        if self.model.task != "detect" or self.model.names != {0: "person"}:
            raise ValueError("Expected the WS5 single-class person.pt detector")
        self.side_model = _load_yolo(side_weights) if side_weights else None
        if self.side_model and (self.side_model.task != "detect"
                                or self.side_model.names.get(0) != "person"):
            raise ValueError("Side detector must have person at class zero")
        self.device = device
        self._detect(np.zeros((480, 640, 3), np.uint8))
        if self.side_model:
            self._detect(np.zeros((240, 320, 3), np.uint8))

    def _detect(self, rgb):
        if rgb.shape not in ((480, 640, 3), (240, 320, 3)) or rgb.dtype != np.uint8:
            raise ValueError("Expected a native WS5 RGB8 camera frame")
        side = rgb.shape[0] == 240
        model = self.side_model if side else self.model
        if model is None:
            raise ValueError("Missing side detector")
        prediction = model.predict(
            cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), imgsz=640,
            conf=SIDE_CONFIDENCE if side else MIN_CONFIDENCE, classes=[0],
            device=self.device, verbose=False, max_det=75)[0]
        rows = prediction.boxes.data.cpu().numpy() if prediction.boxes is not None else ()
        detections = person_boxes(rows, rgb.shape[1], rgb.shape[0])
        if not side and self.side_model is not None:
            # Reuse the already loaded class-0 detector on the centre 320x240
            # of this front image. Its 640 inference spans half the previous FOV.
            # Restore native front pixels before sampling the *front* depth.
            for detail in self._detect(rgb[120:360, 160:480]):
                x0, y0, x1, y1 = detail["box"]
                box = [x0+160, y0+120, x1+160, y1+120]
                if near_ground(box) and not any(overlaps(box, p["box"]) for p in detections):
                    detections.append(dict(box=box, confidence=detail["confidence"],
                                           detail=True))
        return detections

    def _near_car(self, rgb, depth, camera, detections):
        """Resample a 160x120 window only when the front RGB-D view contains a car."""
        if self.side_model is None:
            return
        cars = sedan_returns(rgb, depth.astype(np.float32)*.001, camera)
        if not any(3. <= x-HALF_LENGTH <= LOOKAHEAD_M and
                   1.25 <= abs(y) <= MAX_SIDE_M for x, y in cars):
            return
        # The network sees a larger silhouette, but the depth points and all
        # evidence boxes must stay in the original, synchronized front frame.
        window = cv2.resize(rgb[180:300, 240:400], (320, 240))
        for detail in self._detect(window):
            l, t, r, b = detail["box"]
            box = [240+l//2, 180+t//2, 240+(r+1)//2, 180+(b+1)//2]
            if (4 <= box[2]-box[0] <= 18 and 18 <= box[3]-box[1] <= 48
                    and near_ground(box) and not any(overlaps(box, p["box"]) for p in detections)):
                detections.append(dict(box=box, confidence=detail["confidence"],
                                       detail=True, car_detail=True))

    def _measure_view(self, frame, view, signal, result):
        """Return current world positions, never attach side pixels to front detections."""
        stamp = int(frame.get(view+"_stamp_ns", 0))
        if stamp <= 0 or abs(stamp-result["stamp_ns"]) > MAX_SKEW_NS:
            return []
        if not bool(frame.get(view+"_valid", False)):
            return []
        depth = frame.get(view+"_depth_mm")
        shape = (480, 640) if view == "front" else (240, 320)
        if depth is None or depth.dtype != np.uint16 or depth.shape != shape:
            return []
        pose = np.asarray(frame.get(view+"_pose"), dtype=float)
        k = np.asarray(frame.get(view+"_k"), dtype=float)
        expected = np.asarray(self.reference.k) * (1. if view == "front" else .5)
        if pose.shape != (3,) or not np.isfinite(pose).all():
            return []
        if k.shape != (4,) or not np.allclose(k, expected, atol=.01, rtol=0):
            if view == "front":
                result["status"] = "calibration"
            return []
        rgb = frame.get(view+"_rgb")
        if rgb is None or rgb.shape != (*shape, 3) or rgb.dtype != np.uint8:
            if view == "front":
                result["status"] = "bad_rgb"
            return []
        camera = camera_model(view, k)
        result["views"].append(view)
        observations = []
        detections = self._detect(rgb)
        if view == "front":
            self._near_car(rgb, depth, camera, detections)
        for person in detections:
            if view == "front" and any(not c["reasons"] and _nested_lamp(person["box"], c["box"])
                                       for c in signal["candidates"]):
                result["lamp_overlap"] += 1
                continue
            sample = (box_depth if view == "front" else side_depth)(depth, person["box"])
            if view == "front" and person.get("detail") and sample["reasons"]:
                sample = small_torso_depth(depth, person["box"], sample)
            if sample["reasons"] or sample["z_m"] < .35:
                result["invalid_depth"] += 1
                continue
            xy, height = person_point(sample, camera)
            gap = xy[0] - HALF_LENGTH
            if xy[0] < -HALF_LENGTH or np.hypot(max(0., gap), xy[1]) > LOOKAHEAD_M:
                result["outside_range"] += 1
                continue
            # A crop may magnify a road arrow or a partial lamp. Confirm an
            # upright return of plausible size before accepting the extra box.
            detail = person.get("detail", False)
            size = (person["box"][3]-person["box"][1])*sample["z_m"]/camera.fy
            foot = height-.5*size*np.cos(camera.pitch_rad)
            if height > MAX_CENTRE_HEIGHT_M or (detail and
                    not (.12 <= height <= 1.85 and .55 <= size <= 2.45 and abs(foot) <= .65)):
                result["bad_height"] += 1
                continue
            light = result["signal_z_m"] if view == "front" else None
            delta = None if light is None else round(sample["z_m"] - light, 4)
            measured = dict(person, view=view, view_stamp_ns=stamp, z_m=sample["z_m"],
                            delta_z_m=delta, ahead_m=round(float(gap), 3),
                            height_m=round(float(height), 3))
            if sample.get("torso"):
                measured["torso_depth"] = True
            if detail:
                result["detail_depth"] += 1
            observations.append((transform(xy, pose), measured))
        return observations

    def inspect(self, frame, signal, received=None):
        """Use same-exposure route alignment even outside signal approaches."""
        stamp = int(frame["front_stamp_ns"])
        before, self.tracks = self.tracks, []
        result = dict(stamp_ns=stamp, status="stale", signal=None, signal_z_m=None,
                      people=[], views=[], detail_depth=0, bad_height=0, duplicate=0, invalid_depth=0, outside_range=0, off_path=0, lamp_overlap=0)

        def expired():
            return received is not None and not 0 <= time.monotonic()-received <= .30

        if (stamp <= 0 or stamp <= self.last_stamp or signal["stamp_ns"] != stamp
                or signal["status"] in ("old_stamp", "stale") or expired()):
            return result
        self.last_stamp = stamp
        z = signal.get("signal_z_m")
        if (signal["status"] == "confirmed" and signal["signal"] is not None
                and z is not None and np.isfinite(z) and z > 0):
            result.update(signal=signal["signal"], signal_z_m=z)
        result["status"] = "no_path"
        station = signal.get("station_m")
        pose = np.asarray(frame.get("front_pose"), dtype=float)
        if (self.reference is None or station is None or not np.isfinite(station)
                or pose.shape != (3,) or not np.isfinite(pose).all()):
            return result
        sweep = route_sweep(self.reference.route, station, pose)
        if sweep is None:
            return result
        result["status"] = "no_depth"
        observations = []
        for view in VIEWS:
            observations.extend(self._measure_view(frame, view, signal, result))
            if expired():
                result["status"] = "stale"
                return result
        # In the small overlap between cameras, count a person only once.
        world, candidates = [], []
        for point, person in sorted(observations, key=lambda pair: -pair[1]["confidence"]):
            if any(c["view"] != person["view"] and np.linalg.norm(point-p) < .45
                   for p, c in zip(world, candidates)):
                result["duplicate"] += 1
                continue
            world.append(point)
            candidates.append(person)
        self.tracks = pair_tracks(before, stamp, world, pose[:2])
        for person, point, track in zip(candidates, world, self.tracks):
            relation = path_relation(point, track, sweep)
            if relation is None:
                result["off_path"] += 1
            else:
                result["people"].append(dict(person, **relation, map_xy=point.round(3).tolist()))
        if result["people"] or ("front" in result["views"] and not result["invalid_depth"]):
            result["status"] = "checked"
        return result


def _score_position(box, size, occupied, frame_shape):
    """Try the nearest clear rows above and below a box in a group."""
    left, top, right, bottom = box
    width, height = size
    h, w = frame_shape[:2]
    x = max(0, min((left + right - width)//2, w-width))
    for level in range(6):
        offset = 4 + level * (height + 3)
        for y in (top-offset-height, bottom+offset):
            if y < 64 or y + height > h - 57:
                continue
            if all(x + width + 2 < x0 or x > x1 + 2 or
                   y + height + 2 < y0 or y > y1 + 2 for x0, y0, x1, y1 in occupied):
                return x, y, x + width, y + height
    return None


def annotate_people(frame, result, stamp):
    """A box is valid only for the frame in which the person was found."""
    if result["stamp_ns"] != stamp:
        return
    if "error" in result:
        caption = "PEOPLE OFF"
    elif result.get("status", "checked") != "checked":
        caption = "PEOPLE --   " + result["status"].replace("_", " ").upper()
    else:
        caption = f'PEOPLE {len(result["people"])}   PATH {LOOKAHEAD_M:.0f}m'
    cv2.rectangle(frame, (350, 36), (570, 61), (46, 21, 53), -1)
    cv2.putText(frame, caption, (358, 54), cv2.FONT_HERSHEY_SIMPLEX,
                .50, (250, 195, 255), 1, cv2.LINE_AA)
    for view, x in (("left", 8), ("right", 437)):
        side = [p for p in result["people"] if p.get("view") == view]
        if side:
            closest = min(side, key=lambda p: p["z_m"])
            label = f'{view.upper()}  {len(side)}  Z {closest["z_m"]:.2f}m'
            cv2.rectangle(frame, (x, 67), (x+195, 92), (46, 21, 53), -1)
            cv2.putText(frame, label, (x+4, 85), cv2.FONT_HERSHEY_SIMPLEX,
                        .48, (0, 195, 255), 1, cv2.LINE_AA)
    front = [p for p in result["people"] if p.get("view", "front") == "front"]
    occupied = [person["box"] for person in front]
    for person in front:
        entering = person.get("role") == "entering"
        color = (0, 180, 255) if entering else (222, 91, 251)
        x, y, right, bottom = person["box"]
        cv2.rectangle(frame, (x, y), (right-1, bottom-1), color, 2)
        label = ("ENTER " if entering else "PATH ") + f'{person["confidence"]:.2f}'
        if "z_m" in person:
            label += f' {person["z_m"]:.2f}m'
        font = cv2.FONT_HERSHEY_SIMPLEX
        (width, height), base = cv2.getTextSize(label, font, .44, 1)
        rect = _score_position(person["box"], (width+6, height+base+3), occupied, frame.shape)
        if rect is not None:
            occupied.append(rect)
            px, py, x1, y1 = rect
            cv2.rectangle(frame, (px, py), (x1-1, y1-1), (46, 21, 53), -1)
            cv2.putText(frame, label, (px+3, py+height+1), font, .44,
                        (250, 195, 255), 1, cv2.LINE_AA)
