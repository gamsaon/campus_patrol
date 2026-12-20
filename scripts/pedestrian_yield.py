"""AvSim WS5. Use road paint to slow, measured occupied space to yield."""
import json
from pathlib import Path
from paths import RAM

import cv2
import numpy as np

from patrol_limits import (GRID_TIMEOUT_S, SUDDEN_HINT_MAX_S, SUDDEN_INWARD_MPS,
                           SUDDEN_TTC_S, WALK_APPROACH_KMH, WALK_CAUTION_KMH, YIELD_GAP_M)
from vision_lab.perception_geometry import _crosswalk_grid

PERSON_HINT = (RAM / "ws5_people.json")


def _stripe_runs(white, forward):
    """Apply the existing zebra-spacing test without joining the two masks."""
    rows = np.zeros(len(forward), bool)
    for i in np.flatnonzero(white.sum(axis=1) >= 8):
        edges = np.flatnonzero(np.diff(np.r_[False, white[i], False]))
        begin, end = edges[::2], edges[1::2]
        widths = (end - begin) * .05
        centers = (end + begin)[(widths >= .18) & (widths <= .90)] * .025
        spacing = np.diff(centers)
        rows[i] = np.any((spacing >= .55) & (spacing <= 1.35))
    edges = np.flatnonzero(np.diff(np.r_[False, rows, False]))
    for i, j in zip(edges[::2], edges[1::2]):
        if j-i >= 5:
            return float(forward[i]), float(forward[j-1])
    return None


def zebra(rgb, depth, camera, *, surface=None):
    """Measure paint on the road with the synchronized metre-depth exposure.

    Points are in the vehicle-centre frame. A shadow can depress the entire
    row's brightness. Preserve the ordinary test as a separate alternative.
    """
    forward, u, v = _crosswalk_grid(camera)
    patch = cv2.remap(rgb, u, v, cv2.INTER_LINEAR)
    _, sat, value = cv2.split(cv2.cvtColor(patch, cv2.COLOR_RGB2HSV))
    z = cv2.remap(depth, u, v, cv2.INTER_NEAREST)
    height = camera.height_m - z*(np.sin(camera.pitch_rad) +
                                  (v-camera.cy)/camera.fy*np.cos(camera.pitch_rad))
    road = (z > .35) & (abs(height) < .32)
    valid = (sat < 65) & road
    if surface is not None:
        # Positive support for unmarked pavement. A missed zebra detection
        # alone cannot classify a pedestrian as outside a crosswalk.
        asphalt = road & (value >= 32) & (value <= 158) & (sat < 85)
        baseline = np.partition(value, value.shape[1]//4, axis=1)[:, value.shape[1]//4]
        bright = valid & (value.astype(np.int16) > baseline[:, None].astype(np.int16)+24)
        surface["forward"] = forward
        glare = (value >= 175) & road
        surface["plain"] = ((asphalt.mean(axis=1) >= .70) & (bright.sum(axis=1) <= 3)
                            & (glare.sum(axis=1) < 4))
    fixed = _stripe_runs(valid & (value > 175), forward)
    if fixed is not None:
        return (*fixed, "fixed")
    # A horizontal row spans 3.6 m of road. Estimate asphalt rather than
    # using the brightest pixels (white paint, reflection, headlights).
    q = value.shape[1] // 4
    base = np.partition(value, q, axis=1)[:, q].astype(np.int16)
    cutoff = np.clip(base + 32, 55, 175)
    relative = _stripe_runs(valid & (value > cutoff[:, None]), forward)
    if relative is not None:
        return (*relative, "contrast")
    return None


def publish_people(result, received, path=PERSON_HINT):
    """Only positions, never velocity or brake commands, cross this boundary."""
    pts = [p["map_xy"] for p in result.get("people", ())
           if result.get("status") == "checked" and p.get("role") in ("entering", "in_path")
           and "map_xy" in p]
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(dict(stamp_ns=result["stamp_ns"], received=received,
                                    points=pts), allow_nan=False))
    temp.replace(path)


def person_observation(stamp_ns, now, path=PERSON_HINT):
    """Detector latency may span one or two grids. Never replay stale boxes."""
    try:
        msg = json.loads(path.read_text())
        if not (0 <= now-float(msg["received"]) <= GRID_TIMEOUT_S
                and 0 <= stamp_ns-int(msg["stamp_ns"]) <= 250_000_000):
            return None, ()
        points = np.asarray(msg["points"], dtype=float)
        if points.ndim == 2 and points.shape[1] == 2 and np.isfinite(points).all():
            return int(msg["stamp_ns"]), points
    except (OSError, ValueError, KeyError, OverflowError, TypeError):
        pass
    return None, ()


def person_hints(stamp_ns, now, path=PERSON_HINT):
    return person_observation(stamp_ns, now, path)[1]


def sudden_entry(track, gap, speed, stamp, hint_stamp):
    """Test inward motion of both the centre and edge of a matched depth return.

    The first sight of a person behind a car may already be in the lane.
    Use two or three actual depths, including the latest grid. Never infer
    entry from one compact occupied area, or from an old camera label.
    """
    if (not hint_stamp or not 0 <= stamp-hint_stamp <= SUDDEN_HINT_MAX_S*1e9
            or not np.isfinite(speed) or speed <= .15
            or not 0 <= gap <= min(15., max(YIELD_GAP_M, speed*SUDDEN_TTC_S))):
        return False
    t, s, y, edge = track[-1]
    if abs(y) > 1.25 or abs(t-stamp*1.e-9) > 1.e-5:
        return False
    for t0, s0, y0, edge0 in track[-3:-1]:
        dt = t-t0
        sign = 1 if y0 > 0 else -1
        inward = sign*(y0-y)
        approach = sign*(edge0-edge)
        # Reject centroid jumps caused by an expanding car silhouette or
        # an object moving along the lane. A grid cell spans 20 cm.
        if (.075 <= dt <= .32 and abs(y0) >= .55 and sign*y >= -.15
                and max(.19, SUDDEN_INWARD_MPS*dt) <= inward <= 5.*dt
                and approach >= .16 and abs(approach-inward) <= .15
                and abs(s-s0) <= .12+1.2*dt
                and sign*(track[-2][2]-y) > 0 and sign*(track[-2][3]-edge) > 0):
            return True
    return False


class WalkGuard:
    """Latch a confirmed stripe in metric route coordinates, not for a fixed time."""
    def __init__(self):
        self.previous = self.end = self.start = None
        self.last_stamp = -1
        self.reason = ""
        self.target = None
        self.sudden = False
        self.count = 0
        self.rgbd = []

    def observe(self, stamp_ns, station, band):
        if stamp_ns <= self.last_stamp:
            return
        self.last_stamp = stamp_ns
        if self.end is not None and station > self.end:
            self.start = self.end = None
        before, self.previous = self.previous, None
        if band is None:
            return
        near, far, _ = band
        # Distance from the front bumper, not the rear axle or optical Z.
        start = station+near-2.05
        self.previous = (stamp_ns, start)
        if (before is None or stamp_ns-before[0] > 350_000_000
                or abs(start-before[1]) > 1.5):
            return
        if self.start is None or start > self.end:
            self.start, self.end = start, start+8.
            self.count += 1
        # Once the near edge leaves the camera, do not chase the far edge.
        if abs(start-self.start) < 2.:
            self.end = max(self.end, min(self.start+11., station+far+1.5))

    def _from_parked_car(self, parked, s, y, axis, centre, gap, speed):
        """An RGB-D pedestrian can emerge near lane centre before a grid track settles."""
        if (parked is None or len(self.rgbd) < 2 or not .15 < speed
                or not 0 <= gap <= 15. or abs(y) > 1.25):
            return False
        car_s, car_y = parked
        if not (1.2 <= s-car_s <= 7.5 and 1.45 <= abs(car_y) <= 4.3):
            return False
        normal = np.array([-axis[1], axis[0]]) * np.sign(car_y)
        t, current = self.rgbd[-1]
        side = (current-centre) @ normal
        if not -.50 <= side <= 1.25:
            return False
        # The same car-side approach must be visible in separate RGB-D
        # exposures. Reject lateral jitter, changes of target and road traffic.
        for i, (old, previous) in enumerate(self.rgbd[:-1]):
            dt = (t-old)*1.e-9
            inward = (previous-current) @ normal
            if (.10 <= dt <= .32 and .2 <= side+inward <= 1.9
                    and max(.24, SUDDEN_INWARD_MPS*dt) <= inward <= 5.*dt
                    and abs((previous-current) @ axis) <= .12+.65*dt
                    and all((a[1]-b[1]) @ normal > .015
                            for a, b in zip(self.rgbd[i:], self.rgbd[i+1:]))):
                return True
        return False

    def assess(self, station, tracks, hints, route, index, cars=(), *, speed=0.,
               hint_stamp=None, parked=None, cones=()):
        """Return a soft speed cap and the nearest *measured* priority obstacle.

        A person can already be on the lane when first seen. Motion into the
        lane is not required in the painted area or for a depth-matched person.
        A stationary, off-path bystander is never a stop request.
        """
        self.reason = ""
        self.target = None
        self.sudden = False
        # One sighting can be reused by several grids. Count its timestamp once.
        fresh = hint_stamp and 0 <= self.last_stamp-hint_stamp <= SUDDEN_HINT_MAX_S*1e9
        if len(hints) > 1 or parked is None:
            self.rgbd.clear()
        elif fresh and len(hints) == 1 and (not self.rgbd or hint_stamp > self.rgbd[-1][0]):
            self.rgbd = [(t, p) for t, p in self.rgbd[-3:] if hint_stamp-t <= 320_000_000]
            self.rgbd.append((hint_stamp, np.array(hints[0], dtype=float)))
        active = self.start is not None and station <= self.end
        cap = WALK_APPROACH_KMH / 3.6 if active else None
        nearest = None
        for track in tracks:
            t, s, y, edge = track[-1]
            gap = s-station
            if not 0 <= gap <= 16. or abs(y) > 4.3:
                continue
            paint = active and self.start-2.5 <= s <= self.end
            known = precise = False
            if len(hints) or len(cars):
                i = max(index, min(len(route)-1, np.searchsorted(route[:, 0], s)))
                a = route[i, 3]
                point = route[i, 1:3] + np.array([3.30*np.cos(a)-y*np.sin(a),
                                                   3.30*np.sin(a)+y*np.cos(a)])
                if len(hints):
                    distances = np.linalg.norm(hints-point, axis=1)
                    matches = np.count_nonzero(distances <= .8)
                    known = bool(matches)
                    precise = matches == 1 and distances.min() <= .55
                # A parked car can split into small moving cells as its bumper
                # fills the view. Keep its footprint stop. Do not cancel an
                # independent TTC forecast or an RGB-D person in front of it.
                if len(cars):
                    offset = np.asarray(cars)-point
                    along = offset @ [np.cos(a), np.sin(a)]
                    side = offset @ [-np.sin(a), np.cos(a)]
                    if ((abs(along) <= 1.20) & (abs(side) <= 1.10)).any():
                        if not known:
                            continue
                        precise = False
            t0, s0, y0, edge0 = track[0]
            dt = t-t0
            moving = (len(track) >= 3 and dt >= .19 and abs(y-y0) >= max(.24, .55*dt)
                      and (max(abs(y), abs(y0)) > 1.25 or (len(track) >= 4 and abs(y-y0) >= .45))
                      and abs(y-y0) <= 5.*dt and abs(s-s0) <= 2.5*dt
                      and (edge-edge0)*np.sign(y-y0) >= .20)
            # A fixed cone can supply both a bright stripe and a depth return.
            # Suppress only the paint-only inference at that cone. Keep actual
            # people, lateral motion and separate crossing forecasts independent.
            if (not known and not moving and paint
                    and any(abs(s-a) <= .55 and abs(y-b) <= .45 for a, b in cones)):
                continue
            if not (known or paint or moving):
                continue
            if abs(y) <= 3.2:
                cap = WALK_CAUTION_KMH / 3.6
            if (abs(y) > 1.875 or gap > 15.25 or
                    (not (known or moving) and abs(y) > 1.25)):
                continue
            if nearest is None or gap < nearest:
                nearest = gap
                self.target = (track, known, moving)
                emerging = False
                if (precise and fresh and len(hints) == 1 and parked is not None
                        and self.rgbd and self.rgbd[-1][0] == hint_stamp
                        and abs(t-self.last_stamp*1.e-9) <= 1.e-5):
                    axis = np.array([np.cos(a), np.sin(a)])
                    emerging = self._from_parked_car(parked, s, y, axis,
                                                     route[i, 1:3]+3.30*axis, gap, speed)
                self.sudden = emerging or bool(precise and sudden_entry(
                    track, gap, speed, self.last_stamp, hint_stamp))
                self.reason = ("parked_entry" if emerging else "rgb_depth" if known
                               else "zebra_depth" if paint else "moving_depth")
        return cap, nearest
