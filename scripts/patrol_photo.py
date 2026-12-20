"""Local incident thumbnails. No publication, recording stream or vehicle control."""
from collections import deque
from contextlib import contextmanager
import json
from math import cos, sin
import os
from queue import Empty, Full, Queue
import signal
from tempfile import NamedTemporaryFile
from threading import Event, Thread, current_thread, main_thread
from time import monotonic

import cv2
import numpy as np


def masked_crop(rgb, box, pedestrian):
    """Only the selected box is sharp. Mask the upper body before JPEG encoding."""
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("Expected RGB8")
    h, w = rgb.shape[:2]
    x, y, right, bottom = map(int, box)
    if not (0 <= x < right <= w and 0 <= y < bottom <= h):
        raise ValueError("Invalid detection box")
    span = max(bottom-y, right-x)
    margin = max(3, span//3)
    left, top = max(0, x-margin), max(0, y-margin//2)
    crop = rgb[top:bottom+margin, left:right+margin].copy()
    reveal = (y+bottom+1)//2 if pedestrian else y
    if pedestrian:
        crop[:reveal-top] = (30, 45, 56)
    # Keep incidental bystanders and surroundings outside the selected box coarse.
    tiny = cv2.resize(crop, (9, 8), interpolation=cv2.INTER_AREA)
    result = cv2.resize(tiny, crop.shape[1::-1], interpolation=cv2.INTER_NEAREST)
    result[reveal-top:bottom-top, x-left:right-left] = rgb[reveal:bottom, x:right]
    if pedestrian:
        result[:reveal-top] = (30, 45, 56)
    color = (250, 170, 60) if pedestrian else (65, 235, 220)
    cv2.rectangle(result, (x-left, y-top), (right-left-1, bottom-top-1), color, 1)
    return cv2.cvtColor(result, cv2.COLOR_RGB2BGR)


def write_once(folder, key, rgb, box):
    """Expose a complete masked JPG atomically, even with a concurrent reader."""
    folder.mkdir(mode=0o700, exist_ok=True)
    path = folder / (key+".jpg")
    if path.exists():
        return
    image = masked_crop(rgb, box, key.startswith("P"))
    ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 91])
    if not ok:
        raise OSError("JPEG encoding failed")
    with NamedTemporaryFile(dir=folder, prefix="event_", suffix=".tmp") as fp:
        fp.write(encoded.tobytes())
        fp.flush()
        try:
            os.link(fp.name, path)  # No replacement on duplicate events.
        except FileExistsError:
            pass


def matched_person(route, record, candidates):
    """Reproduce the WalkGuard contact point, rejecting ambiguous matches."""
    station, side = record["station_m"], record["side_m"]
    if not np.isfinite((station, side)).all() or not 0 <= station <= route[-1, 0]:
        return None
    i = int(np.searchsorted(route[:, 0], station-1.e-6))
    x, y, yaw = route[i, 1:4]
    c, s = cos(yaw), sin(yaw)
    target = np.array([x+3.30*c-side*s, y+3.30*s+side*c])
    matches = [p for p in candidates if np.linalg.norm(target-p["map_xy"]) <= .8]
    return matches[0] if len(matches) == 1 else None


class IncidentPhotos:
    """One bounded worker per observer. Missing or late evidence is never replaced."""
    def __init__(self, trial, route=None):
        self.folder = trial / "incident_photos"
        self.route = route
        self.alerts = trial / "alerts.jsonl"
        self.saved = set()
        self.recent = deque(maxlen=6)
        self.pending = deque(maxlen=12)
        self.offset = 0
        self.jobs = Queue(maxsize=4)
        self.stop = Event()
        self.worker = Thread(target=self._run, name="incident_photos", daemon=True)
        self.worker.start()

    def close(self):
        self.stop.set()
        self.worker.join(timeout=.75)

    def people(self, frame, result):
        # NPZ arrays are materialized here while the capture is open. Never
        # keep an NPZ handle or use another image from a different camera.
        try:
            if result.get("status") != "checked":
                return
            stamp = int(result["stamp_ns"])
            if stamp <= 0 or stamp != int(frame["front_stamp_ns"]):
                return
            candidates = [p for p in result["people"] if p["role"] in ("entering", "in_path")]
            if not candidates:
                return
            images = {}
            for person in candidates:
                view = person["view"]
                t = int(person["view_stamp_ns"])
                if (view not in ("front", "left", "right") or t != int(frame[view+"_stamp_ns"])
                        or abs(t-stamp) > 20_000_000 or not bool(frame[view+"_valid"])):
                    return
                if view not in images:
                    images[view] = frame[view+"_rgb"]
            self.jobs.put_nowait((monotonic(), stamp, images, candidates))
        except Full:
            pass
        except Exception as exc:
            print("Skipping pedestrian photo:", exc, flush=True)

    def cones(self, frame, stamp, confirmed):
        try:
            if confirmed and stamp == int(frame["front_stamp_ns"]) and bool(frame["front_valid"]):
                self.jobs.put_nowait((frame["front_rgb"], confirmed))
        except Full:
            pass
        except Exception as exc:
            print("Skipping cone photo:", exc, flush=True)

    def _save(self, key, rgb, box):
        if key not in self.saved:
            write_once(self.folder, key, rgb, box)
            self.saved.add(key)

    def _poll(self):
        # A driver update and the matching observer callback can arrive in either order.
        now = monotonic()
        while self.recent and now-self.recent[0][0] > .75:
            self.recent.popleft()
        if not self.recent:
            return
        try:
            with self.alerts.open("rb") as stream:
                stream.seek(self.offset)
                for line in stream:
                    if not line.endswith(b"\n"):
                        break
                    self.offset += len(line)
                    try:
                        notice = json.loads(line)
                        if (notice["state"] == "active" and type(notice["event"]) is int
                                and notice["event"] > 0 and type(notice["person_stamp_ns"]) is int
                                and 0 <= notice["stamp_ns"]-notice["person_stamp_ns"] <= 250_000_000):
                            self.pending.append((now, notice))
                    except (ValueError, KeyError, TypeError):
                        continue
        except FileNotFoundError:
            return
        for _ in range(len(self.pending)):
            created, record = self.pending.popleft()
            stamp = record["person_stamp_ns"]
            key = f'P{record["event"]:03}'
            if key in self.saved or now-created > .75:
                continue
            frame = next((item for item in self.recent if item[1] == stamp), None)
            if frame is None:
                if stamp > self.recent[-1][1]:
                    self.pending.append((created, record))
                continue
            _, _, images, people = frame
            match = matched_person(self.route, record, people)
            if match is not None:
                self._save(key, images[match["view"]], match["box"])

    def _run(self):
        while True:
            try:
                job = self.jobs.get(timeout=.025)
            except Empty:
                job = None
            try:
                if self.route is None:
                    if job is not None:
                        rgb, confirmed = job
                        for key, box in confirmed.items():
                            self._save(key, rgb, box)
                else:
                    if job is not None:
                        self.recent.append(job)
                    self._poll()
            except Exception as exc:
                print("Skipping incident photo:", exc, flush=True)
            if self.stop.is_set() and self.jobs.empty() and job is None:
                break


@contextmanager
def photo_session(trial, route=None):
    """The launcher enables only incident photos, never a continuous recording."""
    if os.environ.get("WS5_EVENT_PHOTOS") != "1":
        yield None
        return
    try:
        worker = IncidentPhotos(trial, route)
    except RuntimeError as exc:
        print("Incident photos disabled:", exc, flush=True)
        yield None
        return

    def finish(*_):
        raise SystemExit(0)

    previous = signal.signal(signal.SIGTERM, finish) if current_thread() == main_thread() else None
    try:
        yield worker
    finally:
        if previous is not None:
            signal.signal(signal.SIGTERM, previous)
        worker.close()
