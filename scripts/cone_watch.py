"""Report cone sites from the latest WS5 RGB-D exposure. Never publishes commands."""
from dataclasses import dataclass, replace
from datetime import datetime, timezone
import hashlib
import json
from math import cos, hypot, sin
from pathlib import Path
from paths import MODELS, TRIAL, PLAN
import time
import os

import cv2
import numpy as np

from patrol_depth import SIGNAL_INPUT, box_depth, camera_model, transform
from person_watch import person_point
from vision_lab.perception import _load_yolo


CONFIDENCE = .45
MAX_Z_M = 15.
MIN_FRAMES = 3
MAX_GAP_NS = 600_000_000
MATCH_M = 1.1
SITE_M = 10.  # A single AvSim site can contain five cones spanning 8 m.
MAX_AGE_S = .40
PERIOD_S = .18


@dataclass(frozen=True)
class Observation:
    x: float
    y: float
    station: float
    confidence: float
    box: tuple = ()

    def distance(self, other):
        # A nearby parallel lane may be kilometres away along the patrol.
        return max(hypot(self.x-other.x, self.y-other.y), abs(self.station-other.station))


class SiteBook:
    """Require stationary evidence first, then count at most one hit per site per exposure."""

    def __init__(self, stages):
        self.stages = stages
        self.pending = []
        self.events = []
        self.confirmed = {}
        self.last = 0

    def record(self, stamp, seen, points):
        self.confirmed = {}
        if stamp <= self.last:
            return False
        if stamp-self.last > MAX_GAP_NS:
            self.pending.clear()
        self.last = stamp
        previous, self.pending = self.pending, []
        updated = set()
        for point in sorted(points, key=lambda p: -p.confidence):
            # One-to-one association with the previous image. The first
            # observation is the anchor so a moving return cannot walk a site.
            nearest = min(previous, key=lambda t: t[0].distance(point), default=None)
            if nearest and nearest[0].distance(point) <= MATCH_M:
                previous.remove(nearest)
                anchor, first, start, count = nearest
            else:
                anchor, first, start, count = point, seen, stamp, 0
            self.pending.append((anchor, first, start, count+1))
            if count+1 < MIN_FRAMES:
                continue

            def distance(event):
                return point.distance(Observation(event["x_m"], event["y_m"],
                                                  event["station_m"], 0.))

            event = min(self.events, key=distance, default=None)
            if event is None or distance(event) > SITE_M:
                stage = next(s for s in self.stages if s["plan_m"] >= point.station)
                event = dict(id=f"C{len(self.events)+1:03}", kind="cone", status="접수",
                             x_m=round(point.x, 3), y_m=round(point.y, 3),
                             station_m=round(point.station, 2),
                             segment=f'{stage["step"]} · {stage["name"]} 방면',
                             first_seen=first, first_stamp_ns=str(start), hits=0, confidence=0.)
                self.events.append(event)
            if event["id"] not in updated:
                if point.box:
                    self.confirmed[event["id"]] = point.box
                event.update(last_seen=seen, last_stamp_ns=str(stamp), hits=event["hits"]+1,
                             confidence=max(event["confidence"], round(point.confidence, 4)))
                updated.add(event["id"])
        return bool(updated)


class Projection:
    """Match the local driving pose to the edited course, as in course_rviz.estimate."""

    def __init__(self, plan):
        self.route = np.load(plan / "drive.npy")
        self.lane = np.loadtxt(plan / "course.csv", delimiter=",", skiprows=1)
        self.arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(self.lane[:, :2], axis=0), axis=1))]
        self.stages = json.loads((plan / "lap.json").read_text())["stages"]
        self.digest = hashlib.sha256((plan / "course.csv").read_bytes()).hexdigest()

    def locate(self, hint, pose):
        if pose.shape != (3,) or not np.isfinite([hint, *pose]).all():
            return None
        if not 0 <= hint <= self.route[-1, 4]:
            return None
        j = int(np.searchsorted(self.route[:, 4], hint))
        local = self.route[max(0, j-60):j+61]
        distances = np.linalg.norm(local[:, 1:3]-pose[:2], axis=1)
        i = int(distances.argmin())
        ref = local[i]
        if distances[i] > 1.5 or cos(pose[2]-ref[3]) < .966:
            return None
        s = ref[4]
        x, y, heading = [np.interp(s, self.arc, a) for a in self.lane[:, :3].T]
        theta = heading-ref[3]
        dx, dy = pose[:2]-ref[1:3]
        rear = (x+dx*cos(theta)-dy*sin(theta), y+dx*sin(theta)+dy*cos(theta), pose[2]+theta)
        return rear, s

    def project(self, location, xy, score):
        rear, station = location
        x, y = transform(np.asarray([xy]), rear)[0]
        # Limit the search to the arm of the junction currently being driven.
        lo, hi = np.searchsorted(self.arc, (station-2., station+22.))
        d = np.linalg.norm(self.lane[lo:hi, 3:5]-[x, y], axis=1)
        if not len(d) or d.min() > 4.5:
            return None
        s = min(self.stages[-1]["plan_m"], self.arc[lo+int(d.argmin())])
        return Observation(float(x), float(y), float(s), float(score))


def make_detector(weights, device="0"):
    model = _load_yolo(weights)
    if model.names.get(2) != "cone":
        raise ValueError("Expected WS5 mission_objects.pt with cone class 2")

    def detect(rgb):
        result = model.predict(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), imgsz=640,
                               conf=CONFIDENCE, classes=[2], device=device, verbose=False)[0]
        return result.boxes.data.cpu().numpy() if result.boxes is not None else ()

    detect(np.zeros((480, 640, 3), np.uint8))
    return detect


def observations(frame, project, detect):
    if not bool(frame["front_valid"]):
        return []
    k = frame["front_k"]
    if np.shape(k) != (4,) or not np.allclose(k, [320, 320, 320, 240], rtol=0, atol=.01):
        return []
    location = project.locate(float(frame["station"]), np.asarray(frame["front_pose"]))
    if location is None:
        return []
    rgb, depth = frame["front_rgb"], frame["front_depth_mm"]
    if (rgb.shape != (480, 640, 3) or rgb.dtype != np.uint8 or
            depth.shape != rgb.shape[:2] or depth.dtype != np.uint16):
        return []
    camera = camera_model("front", k)
    points = []
    for row in detect(rgb):
        if len(row) != 6 or not np.isfinite(row).all():
            continue
        x, y, right, bottom, score, label = row
        if label != 2 or not CONFIDENCE <= score <= 1:
            continue
        if not (0 <= x < right <= 640 and 0 <= y < bottom <= 480 and bottom-y >= 9):
            continue
        box = tuple(round(float(v)) for v in row[:4])
        sample = box_depth(depth, box)
        if sample["reasons"] or not .5 <= sample["z_m"] <= MAX_Z_M:
            continue
        xy, height = person_point(sample, camera)
        size = (bottom-y)*sample["z_m"]/camera.fy
        if not (.24 <= size <= 1.35 and -.15 <= height <= 1.15 and abs(height-size/2) < .65):
            continue
        point = project.project(location, xy, score)
        if point is not None:
            points.append(replace(point, box=box))
    return points


def write_events(path, digest, events):
    # Operator decisions are stored separately. A frame can never undo them.
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(dict(course_sha256=digest, events=events),
                              ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(path)


def live(project, detect, path, source=SIGNAL_INPUT, photos=None):
    book = SiteBook(project.stages)
    if path.exists():
        raise FileExistsError(path)
    write_events(path, project.digest, [])
    change = None
    while True:
        if not source.exists() or source.stat().st_mtime_ns == change:
            time.sleep(.025)
            continue
        started = time.monotonic()
        change = source.stat().st_mtime_ns
        with np.load(source) as frame:
            stamp, received = int(frame["front_stamp_ns"]), float(frame["received"])
            if stamp <= book.last or not 0 <= started-received <= MAX_AGE_S:
                continue
            seen = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
            points = observations(frame, project, detect)
            if time.monotonic()-received <= MAX_AGE_S and book.record(stamp, seen, points):
                write_events(path, project.digest, book.events)
                if photos is not None:
                    photos.cones(frame, stamp, book.confirmed)
        time.sleep(max(0., PERIOD_S-(time.monotonic()-started)))


if __name__ == "__main__":
    from patrol_photo import photo_session
    cv2.setNumThreads(1)
    with photo_session(TRIAL) as photos:
        live(Projection(PLAN), make_detector(str(MODELS / "mission_objects.pt"), os.getenv("PATROL_DEVICE", "0")),
             (TRIAL / "cone_events.json"), photos=photos)
