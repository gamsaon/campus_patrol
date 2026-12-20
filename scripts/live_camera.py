"""Encode the latest WS5 observation for the local dashboard, outside the driver."""

import base64
import json
import os
from pathlib import Path
import time
from zipfile import BadZipFile

import cv2
import numpy as np

from patrol_alert import paint_alert
from patrol_depth import MAX_SKEW_NS, PREVIEW, PREVIEW_REQUEST
from road_overlay import overlay
from signal_watch import annotate


from paths import RAM, TRIAL
OUTPUT = RAM / "camera.json"
FRAME_ERRORS = (OSError, EOFError, BadZipFile, ValueError, TypeError, KeyError,
                IndexError, OverflowError, AttributeError, cv2.error)


def tail(path):
    """Bound the read even on long laps. Ignore the last row until complete."""
    try:
        with path.open("rb") as stream:
            stream.seek(max(0, stream.seek(0, os.SEEK_END)-8192))
            return stream.read().split(b"\n")[:-1]
    except OSError:
        return []


def speed_at(rows, stamp):
    best, speed = .20, None
    for line in reversed(rows):
        fields = line.split(b",", 9)
        try:
            dt = abs(float(fields[1])-stamp*1.e-9)
            value = float(fields[8])
        except (ValueError, IndexError):
            continue
        if dt < best and np.isfinite(value):
            best, speed = dt, value
    return speed


def jpeg(bgr):
    ok, encoded = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 82])
    if not ok:
        raise ValueError("JPEG encoding failed")
    return base64.b64encode(encoded).decode("ascii")


def side_image(data, view, stamp, people):
    """A missing or stale side exposure never carries over from the last frame."""
    try:
        other = int(data[view+"_stamp_ns"])
        if (other <= 0 or abs(stamp-other) > MAX_SKEW_NS
                or not bool(data[view+"_valid"])):
            return None
        rgb = data[view+"_rgb"]
        if rgb.shape != (240, 320, 3) or rgb.dtype != np.uint8:
            return None
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        for item in people or ():
            if item.get("view") == view and item.get("view_stamp_ns") == other:
                x, y, right, bottom = item["box"]
                colour = (0, 180, 255) if item.get("role") == "entering" else (222, 91, 251)
                cv2.rectangle(bgr, (x, y), (right-1, bottom-1), colour, 2)
        return jpeg(bgr)
    except FRAME_ERRORS:
        return None


def render(data, trial):
    """Overlay only measurements from this exposure, keeping the source receive time."""
    stamp, received = int(data["front_stamp_ns"]), float(data["received"])
    rgb = data["front_rgb"]
    if (stamp <= 0 or not np.isfinite(received) or received <= 0
            or rgb.shape != (480, 640, 3) or rgb.dtype != np.uint8):
        raise ValueError("Invalid front observation")
    speed = speed_at(tail(trial / "drive.csv"), stamp)
    station = float(data["station"])
    frame, _, _ = overlay(rgb, data["front_k"], speed or 0., station, depth=data)
    if speed is None:
        # The viewer can start before the first speed measurement arrives.
        frame[:36, 400:] = (23, 16, 9)
        cv2.putText(frame, f"-- km/h   {station:.1f} m", (402, 23),
                    cv2.FONT_HERSHEY_SIMPLEX, .5, (236, 250, 255), 1, cv2.LINE_AA)
    people = None
    if "signal" in data:
        result = json.loads(str(data["signal"]))
        if result.get("stamp_ns") == stamp:
            person = result.get("person_frame", {})
            if person.get("stamp_ns") == stamp and person.get("status") == "checked":
                people = person["people"]
            annotate(frame, result)
    alerts = tail(trial / "alerts.jsonl")
    if alerts:
        try:
            paint_alert(frame, json.loads(alerts[-1]), time.monotonic())
        except FRAME_ERRORS:
            pass
    return dict(seq=str(stamp), received=received, front=jpeg(frame),
                left=side_image(data, "left", stamp, people),
                right=side_image(data, "right", stamp, people),
                confirmed=len(data["front_confirmed_uv"]),
                people=len(people) if people is not None else None)


def publish(source, dest, trial, previous):
    with np.load(source, allow_pickle=False) as data:
        stamp = int(data["front_stamp_ns"])
        if stamp <= previous:
            return previous
        packet = render(data, trial)
    temp = dest.with_suffix(".tmp")
    temp.write_text(json.dumps(packet, allow_nan=False, separators=(",", ":")))
    temp.replace(dest)
    return stamp


def main():
    cv2.setNumThreads(1)
    os.umask(0o077)
    version = None
    previous = 0
    next_log = 0.
    # PREVIEW_REQUEST is a shared flag in the ephemeral container. Other
    # viewers may remove it or still depend on it when this process exits.
    while True:
        try:
            if not PREVIEW_REQUEST.exists():
                PREVIEW_REQUEST.touch()
            stat = PREVIEW.stat()
            current = (stat.st_ino, stat.st_mtime_ns)
            if current != version:
                version = current
                previous = publish(PREVIEW, OUTPUT, TRIAL, previous)
        except FileNotFoundError:
            pass
        except FRAME_ERRORS as exc:
            if time.monotonic() >= next_log:
                print(f"Skipping dashboard frame: {exc}", flush=True)
                next_log = time.monotonic()+5.
        time.sleep(.01)


if __name__ == "__main__":
    main()
