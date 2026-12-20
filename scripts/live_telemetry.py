"""Incremental read-only WS5 dashboard feed. No ROS or simulator connection."""
import csv
import json
from math import cos, degrees, hypot, isfinite, sin
import os
from pathlib import Path
import time

import numpy as np

from patrol_siren import MAX_AGE, fresh


def _alert(path):
    """Only display the latest completed warning while the siren considers it fresh."""
    try:
        with path.open("rb") as stream:
            info = os.fstat(stream.fileno())
            if time.time() - info.st_mtime > MAX_AGE:
                return None
            stream.seek(max(0, info.st_size - 4096))
            packet = json.loads(stream.read().rsplit(b"\n", 2)[-2])
        if fresh(packet, time.monotonic()) and packet["state"] == "active":
            context = packet.get("context")
            return {"context": context if context in ("possible_jaywalk", "crosswalk") else "unknown",
                    "sudden": packet.get("sudden") is True}
    except (OSError, ValueError, IndexError):
        pass
    return None


class LiveTelemetry:
    """One instance per trial. Read complete CSV records, retaining a bounded trail."""

    def __init__(self, route, folder):
        self.route = route
        self.folder = Path(folder)
        # np.interp otherwise copies the entire strided lane for each sample.
        self.columns = np.ascontiguousarray(route.lane[:, :3].T)
        # WS5's map-to-odom transform is the body pose at the start of the course.
        self.ox, self.oy = route.lane[0, 3:5]
        self.oa = route.lane[0, 2]
        self._reset(None)

    def _reset(self, identity):
        self.identity = identity
        self.offset = 0
        self.fields = None
        self.latest = None
        self.updated = 0.
        self.trail = []
        self.wheels = []
        self.spacing = .5

    def _sample(self, row):
        elapsed, s, progress, x, y, yaw, speed, cmd, steer, wx, wy, wa = (
            float(row[k]) for k in ("time", "s", "plan_s", "x", "y", "yaw", "speed",
                                    "cmd", "steering", "odom_x", "odom_y", "odom_yaw"))
        if not (0 <= s <= self.route.drive[-1, 0]+.05 and elapsed >= 0 and progress >= 0):
            raise ValueError("invalid drive station")

        # Match course_rviz.estimate. Rotate the rear-axle residual into the
        # mapped lane, then shift by 1.25 m to the vehicle centre.
        ref = self.route.drive[round(10*s)]
        bx, by, heading = (np.interp(progress, self.route.arc, col) for col in self.columns)
        theta = heading - ref[3]
        dx, dy = x-ref[1], y-ref[2]
        yaw += theta
        x = bx + dx*cos(theta) - dy*sin(theta) + 1.25*cos(yaw)
        y = by + dx*sin(theta) + dy*cos(theta) + 1.25*sin(yaw)

        # Wheel odometry gets only the fixed map-to-odom transform.
        ox = self.ox + wx*cos(self.oa) - wy*sin(self.oa)
        oy = self.oy + wx*sin(self.oa) + wy*cos(self.oa)
        gap = row.get("obstacle_gap_m")
        gap = float(gap) if gap else None
        speed, cmd, steer = 3.6*speed, 3.6*cmd, degrees(steer)
        if not all(map(isfinite, (elapsed, progress, x, y, yaw, speed, cmd, steer, ox, oy, wa))):
            raise ValueError("non-finite telemetry")
        return dict(elapsed_s=elapsed, distance_m=progress, speed_kmh=round(speed, 2),
                    cmd_kmh=round(cmd, 2), steer_deg=round(steer, 2),
                    mode=row.get("mode"), light=row.get("light"),
                    obstacle=row.get("obstacle_state"), school=row.get("school_state"),
                    gap_m=gap if gap is not None and isfinite(gap) else None,
                    x=round(float(x), 3), y=round(float(y), 3), yaw=float(yaw),
                    odom_x=round(float(ox), 3), odom_y=round(float(oy), 3),
                    odom_yaw=float(wa+self.oa))

    def _append(self, sample):
        point = [sample["x"], sample["y"]]
        wheel = [sample["odom_x"], sample["odom_y"]]
        if (not self.trail or hypot(point[0]-self.trail[-1][0], point[1]-self.trail[-1][1])
                >= self.spacing):
            self.trail.append(point)
            self.wheels.append(wheel)
            if len(self.trail) >= 600:
                self.trail = self.trail[::2]
                self.wheels = self.wheels[::2]
                self.spacing *= 2
        self.latest = sample

    def read(self):
        try:
            with (self.folder / "drive.csv").open("rb") as stream:
                info = os.fstat(stream.fileno())
                identity = (info.st_dev, info.st_ino)
                if identity != self.identity or info.st_size < self.offset:
                    self._reset(identity)
                stream.seek(self.offset)
                # Bound this read to the observed file size. A partly written
                # line will be retried on the next poll without refreshing age.
                while stream.tell() < info.st_size:
                    line = stream.readline(info.st_size - stream.tell())
                    if not line.endswith(b"\n"):
                        break
                    self.offset = stream.tell()
                    try:
                        values = next(csv.reader([line.decode("utf-8")], strict=True))
                        if self.fields is None:
                            self.fields = values
                            continue
                        row = dict(zip(self.fields, values, strict=True))
                        self._append(self._sample(row))
                        self.updated = info.st_mtime
                    except (ValueError, KeyError, IndexError, OverflowError, csv.Error):
                        continue
        except FileNotFoundError:
            self._reset(None)
        if self.latest is None:
            return None
        point = [self.latest["x"], self.latest["y"]]
        wheel = [self.latest["odom_x"], self.latest["odom_y"]]
        tail = self.trail[-1] != point or self.wheels[-1] != wheel
        return dict(self.latest, age_ms=max(0, round((time.time()-self.updated)*1000)),
                    trail=self.trail+([point] if tail else []),
                    odom_trail=self.wheels+([wheel] if tail else []),
                    alert=_alert(self.folder / "alerts.jsonl"))
