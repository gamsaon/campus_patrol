"""WS5 camera signal observations. Only the course driver publishes commands."""
import argparse
import hashlib
import json
import os
import time
from contextlib import ExitStack
from pathlib import Path
from paths import RAM, MODELS, TRIAL, PLAN

import cv2
import numpy as np

from patrol_depth import (PREVIEW, PREVIEW_REQUEST, SIGNAL_INPUT, box_depth, camera_model,
                          write_preview)
from signal_stop import publish_decision
from vision_lab.course_landmark_observation import observe_stop_line
from vision_lab.perception import Perception, _signal_housings
from vision_lab.perception_geometry import crosswalk_band
from vision_lab.perception_markers import read_front_signal


REFERENCE = Path(__file__).with_name("signal_reference.json")
# Initial bounds from the paired RGB-D review. All distances are optical Z.
PIXELS = 24
DEPTH_M = 1.5
MAX_GAP_NS = 350_000_000
MAX_AGE_S = 0.30
MIN_CONF = 0.12
MIN_SIZE = 16


class Reference:
    """Each approach has its own samples in the edited route's station coordinates."""

    def __init__(self, plan, source=REFERENCE):
        data = json.loads(source.read_text())
        for name, key in (("drive.npy", "drive_sha256"), ("lap.json", "lap_sha256")):
            if hashlib.sha256((plan / name).read_bytes()).hexdigest() != data[key]:
                raise ValueError(f"Signal calibration does not match {name}")
        self.k = np.array(data["front_k"])
        self.route = np.load(plan / "drive.npy")
        steps = json.loads((plan / "lap.json").read_text())["stages"]
        by_step = {s["step"]: s for s in steps}
        self.ranges = []
        self.crosswalk_offsets = {}
        for approach in data["approaches"]:
            key, turn = approach["step"], approach["turn"]
            stage = by_step[key] if key != "start" else {"turn": "straight", "plan_m": 0.}
            if turn != stage["turn"] or turn not in ("straight", "left", "right"):
                raise ValueError(f"Wrong approach direction at {key}")
            samples = np.asarray(approach.get("samples", []), dtype=float)
            if (samples.ndim != 2 or samples.shape[1] != 4 or len(samples) < 2
                    or not np.isfinite(samples).all() or np.any(np.diff(samples[:, 0]) <= 0)
                    or np.any(samples[:, 3] <= 0)):
                raise ValueError(f"Bad signal samples for {key}")
            if "crosswalk_offset_m" in approach:
                offset = float(approach["crosswalk_offset_m"])
                if not .65 <= offset <= 3.5:
                    raise ValueError(f"Bad crosswalk offset for {key}")
                self.crosswalk_offsets[approach["id"]] = offset
            self.ranges.append((approach["id"], turn, stage["plan_m"], samples))

    def at(self, station):
        for number, turn, _, samples in self.ranges:
            if samples[0, 0] <= station <= samples[-1, 0]:
                return number, turn, [float(np.interp(station, samples[:, 0], a))
                                      for a in samples[:, 1:].T]
        return None, None, None

    def near_projection(self, number, candidate, expected):
        """Near the lamp, check its vertical pixel against the same approach at measured Z."""
        if candidate["reasons"] != ["position"] or candidate.get("z_m") is None:
            return
        z = candidate["z_m"]
        u, v = candidate["uv"]
        if z > 10. or abs(z-expected[2]) > DEPTH_M or abs(u-expected[0]) > 12:
            return
        samples = next(data for idx, _, _, data in self.ranges if number == idx)
        # Skip non-monotonic segments, extrapolation, and ambiguous depths.
        indices = np.flatnonzero((samples[:-1, 3] >= z) & (samples[1:, 3] < z))
        if len(indices) != 1:
            return
        i = indices[0]
        a, b = samples[i:i+2, 1:]
        ref = a + (b-a)*((z-a[2])/(b[2]-a[2]))
        if abs(u-ref[0]) <= 12 and abs(v-ref[1]) <= 8:
            candidate["depth_uv"] = [round(float(t), 2) for t in ref[:2]]
            candidate["reasons"] = []

    def station(self, hint, pose):
        # Use the exposure-time rear axle pose. The index hint only selects a
        # local stretch so revisiting the same crossing cannot switch branches.
        if not np.isfinite([hint, *pose]).all():
            return None
        j = int(np.searchsorted(self.route[:, 4], hint))
        local = self.route[max(0, j - 60):j + 61]
        if not len(local):
            return None
        d = np.linalg.norm(local[:, 1:3] - pose[:2], axis=1)
        i = int(d.argmin())
        if d[i] > 1.5 or np.cos(local[i, 3] - pose[2]) < np.cos(np.deg2rad(15)):
            return None
        return float(local[i, 4])


def line_distance(image, camera, offset):
    """Identify direct stripe measurements separately from a crosswalk estimate."""
    band = crosswalk_band(image, camera)
    line = observe_stop_line(image, camera, crosswalk_band_m=band)
    if line is not None:
        return line, "stripe"
    if offset is not None and band is not None:
        near, far = band
        if 2.0 <= far - near <= 4.0 and 3.25 <= near - offset <= 16.:
            return near - offset, "crosswalk_estimate"
    return None, None


def measure(detection, depth, expected):
    entry = dict(box=list(detection.box), confidence=round(detection.confidence, 4),
                 **box_depth(depth, detection.box))
    u, v = entry["uv"]
    reasons = entry["reasons"]
    if abs(u - expected[0]) > PIXELS or abs(v - expected[1]) > PIXELS:
        reasons.insert(0, "position")
    if entry["z_m"] is not None and abs(entry["z_m"] - expected[2]) > DEPTH_M:
        reasons.append("depth")
    return entry


def make_detector(weights, device):
    detector = Perception(dict(yolo_weights=str(weights), yolo_device=device,
                               yolo_confidence=MIN_CONF, yolo_imgsz=640,
                               min_box_long_side_px={"traffic_light": MIN_SIZE}))
    if detector.model.names != {0: "traffic_light"}:
        raise ValueError("Expected the single-class WS5 traffic_light.pt model")

    def detect(bgr, camera):
        return _signal_housings(detector._model_detections(bgr, camera))

    detect(np.zeros((480, 640, 3), np.uint8), camera_model("front", (320, 320, 320, 240)))
    return detect


class SignalWatch:
    def __init__(self, reference, detect):
        self.reference = reference
        self.detect = detect
        self.previous = None
        self.last_stamp = -1

    def inspect(self, frame, received=None):
        stamp = int(frame["front_stamp_ns"])
        before, self.previous = self.previous, None
        station = self.reference.station(float(frame["station"]), frame["front_pose"])
        result = dict(stamp_ns=stamp, station_m=station, signal=None, turn=None,
                      expected=None, candidates=[], color="unknown", line_m=None)

        def finish(status):
            result["status"] = status
            return result

        if stamp <= 0 or stamp <= self.last_stamp:
            return finish("old_stamp")
        self.last_stamp = stamp
        if station is None:
            return finish("pose_unknown")
        number, turn, expected = self.reference.at(station)
        result.update(signal=number, turn=turn, expected=expected)
        if expected is None:
            return finish("outside_reference")
        if received is not None and time.monotonic() - received > MAX_AGE_S:
            return finish("stale")
        if not np.allclose(frame["front_k"], self.reference.k, atol=.01, rtol=0):
            return finish("calibration")
        rgb = frame["front_rgb"]
        if rgb.shape != (480, 640, 3) or rgb.dtype != np.uint8:
            return finish("bad_rgb")
        camera = camera_model("front", frame["front_k"])
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        result["line_m"], result["line_source"] = line_distance(
            bgr, camera, self.reference.crosswalk_offsets.get(number))
        if not bool(frame["front_valid"]):
            return finish("missing_depth")
        depth = frame["front_depth_mm"]
        if depth.dtype != np.uint16 or depth.shape != rgb.shape[:2]:
            return finish("bad_depth")
        for d in self.detect(bgr, camera):
            candidate = measure(d, depth, expected)
            self.reference.near_projection(number, candidate, expected)
            result["candidates"].append(candidate)
        valid = [c for c in result["candidates"] if not c["reasons"]]
        if received is not None and time.monotonic() - received > MAX_AGE_S:
            return finish("stale")
        if len(valid) != 1:
            return finish("ambiguous" if valid else "no_match")
        chosen = valid[0]
        x, y, right, bottom = chosen["box"]
        color = read_front_signal(bgr[y:bottom, x:right])
        chosen["lamp"] = color
        if color == "unknown":
            return finish("unreadable")
        self.previous = (number, color, stamp)
        if not before or before[:2] != (number, color) or stamp - before[2] > MAX_GAP_NS:
            return finish("pending")
        result["color"] = color
        result["signal_z_m"] = chosen["z_m"]
        return finish("confirmed")


def annotate(frame, result):
    """Draw on the existing BGR front overlay, never on the detector input."""
    if "person_frame" in result:
        from person_watch import annotate_people
        annotate_people(frame, result["person_frame"], result["stamp_ns"])
    expected = result["expected"]
    if expected:
        u, v = map(round, expected[:2])
        cv2.rectangle(frame, (u-PIXELS, v-PIXELS), (u+PIXELS, v+PIXELS), (246, 212, 130), 1)
    for c in result["candidates"]:
        x, y, right, bottom = c["box"]
        reasons = c["reasons"]
        color = ((80, 146, 255) if reasons else (128, 255, 105)
                 if result["status"] == "confirmed" else (40, 233, 255))
        cv2.rectangle(frame, (x, y), (right, bottom), color, 2)
        cv2.circle(frame, tuple(c["uv"]), 2, color, -1)
        value = "--" if c["z_m"] is None else f'{c["z_m"]:.2f}m'
        label = f'{c["confidence"]:.2f} {value} {"+".join(reasons)}'.strip()
        width = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, .41, 1)[0][0]
        lx = min(x, 634-width)
        ly = min(bottom + 16, 395)
        cv2.rectangle(frame, (lx, ly-13), (lx+width+5, ly+4), (24, 30, 32), -1)
        cv2.putText(frame, label, (lx+2, ly), cv2.FONT_HERSHEY_SIMPLEX, .41, color, 1, cv2.LINE_AA)
    if expected is not None or result["status"] != "outside_reference":
        line = result["line_m"]
        status = f'S{result["signal"] or "-"}  {result["status"].upper()}'
        if result["color"] != "unknown":
            status += "  " + result["color"].upper()
        if expected:
            status += f'   Zref {expected[2]:.1f}m'
        if line is not None:
            kind = "est." if result.get("line_source") == "crosswalk_estimate" else "line"
            status += f'   {kind} {line:.1f}m'
        cv2.rectangle(frame, (0, 450), (639, 479), (24, 30, 32), -1)
        cv2.putText(frame, status, (8, 470), cv2.FONT_HERSHEY_SIMPLEX, .48,
                    (240, 246, 250), 1, cv2.LINE_AA)


def live(watch, log, people=None, people_log=None, photos=None):
    # The viewer and the optional incident recorder never publish commands.
    (RAM / "ws5_signal_ready").touch()
    previous = None
    last_change = None
    while True:
        if not SIGNAL_INPUT.exists() or SIGNAL_INPUT.stat().st_mtime_ns == last_change:
            time.sleep(.01)
            continue
        last_change = SIGNAL_INPUT.stat().st_mtime_ns
        with np.load(SIGNAL_INPUT) as data:
            stamp = int(data["front_stamp_ns"])
            if stamp == watch.last_stamp:
                continue
            received = float(data["received"])
            result = watch.inspect(data, received)
            result["age_ms"] = round(1000 * (time.monotonic() - received), 1)
            publish_decision(result, received)
            encoded = json.dumps(result, separators=(",", ":"), allow_nan=False)
            state = (result["signal"], result["status"])
            if result["expected"] is not None or state != previous:
                print(encoded, file=log, flush=True)
            previous = state
            # The signal decision is published first, independent of people.
            if people is not None:
                try:
                    boxes = people.inspect(data, result, received)
                    if os.environ.get("WS5_OBSTACLES") == "1":
                        from pedestrian_yield import publish_people
                        publish_people(boxes, received)
                except Exception as exc:
                    # Do not let a faulty secondary detector block subsequent
                    # signal updates or re-display boxes from a previous image.
                    boxes = dict(stamp_ns=stamp, people=[], error=str(exc))
                    print("Pedestrian hints disabled:", exc, flush=True)
                    people = None
                print(json.dumps(boxes, separators=(",", ":"), allow_nan=False),
                      file=people_log, flush=True)
                if photos is not None:
                    photos.people(data, boxes)
                if PREVIEW_REQUEST.is_file():
                    encoded = json.dumps(dict(result, person_frame=boxes), allow_nan=False)
            if PREVIEW_REQUEST.is_file():
                skip = () if os.getenv("WS5_LIVE") == "1" else ("received", "left_rgb", "right_rgb")
                fields = {k: data[k] for k in data.files
                          if k not in skip and not k.endswith("_depth_mm")}
                fields["signal"] = encoded
                write_preview(PREVIEW, fields)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=PLAN)
    parser.add_argument("--weights", type=Path, default=(MODELS / "traffic_light.pt"))
    parser.add_argument("--device", default=os.getenv("PATROL_DEVICE", "0"))
    parser.add_argument("--output", type=Path, default=(TRIAL / "signals.jsonl"))
    args = parser.parse_args()
    cv2.setNumThreads(1)
    ref = Reference(args.plan)
    watch = SignalWatch(ref, make_detector(args.weights, args.device))
    with ExitStack() as files:
        log = files.enter_context(args.output.open("x"))
        people = people_log = None
        if os.environ.get("WS5_PEOPLE") == "1":
            from person_watch import PersonWatch
            people = PersonWatch(str(MODELS / "person.pt"), args.device, ref,
                                 side_weights=str(MODELS / "yolo11n.pt"))
            people_log = files.enter_context(args.output.with_name("people.jsonl").open("x"))
        photos = None
        if people is not None and os.environ.get("WS5_OBSTACLES") == "1":
            from patrol_photo import photo_session
            photos = files.enter_context(photo_session(args.output.parent, ref.route))
        live(watch, log, people, people_log, photos)


if __name__ == "__main__":
    main()
