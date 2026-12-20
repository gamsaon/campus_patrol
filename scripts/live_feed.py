"""Read-only, latest-only WS5 web view. No network connection to Docker."""
import hashlib
import json
import math
import os
from pathlib import Path
import re
from threading import Lock
import time


from paths import ROOT, PLAN as MAP, RAM
ID = hashlib.sha256(os.fsencode(ROOT)).hexdigest()[:12]
RUN = re.compile(r"(?:[A-Za-z0-9][A-Za-z0-9_-]*|seed_batch_\d{8}_\d{6}_\d{6}/seed_\d+)")
PLAN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*")


def prepare(folder, plan, seed=None):
    run = folder.resolve().relative_to(ROOT).as_posix()
    if (plan != MAP or not RUN.fullmatch(run)
            or not PLAN.fullmatch(plan.name)):
        raise ValueError("주행 폴더나 지도 경로를 확인하세요.")
    RAM.mkdir(mode=0o700, exist_ok=True)
    stat = RAM.lstat()
    if RAM.is_symlink() or stat.st_uid != os.getuid() or stat.st_mode & 0o077:
        raise ValueError("실시간 표시 메모리의 소유자와 권한을 확인하세요.")
    (RAM / "camera.json").unlink(missing_ok=True)
    temp = RAM / "session.tmp"
    temp.write_text(json.dumps(dict(run=run, plan=plan.name, seed=seed,
                                    started=time.monotonic())))
    temp.replace(RAM / "session.json")
    return RAM


def current_camera(path, after, started):
    """Expire by ROS acquisition time, not by browser poll time or JPEG encoding."""
    try:
        if path.is_symlink() or path.stat().st_size > 2_000_000:
            return None
        frame = json.loads(path.read_bytes())
        received = float(frame["received"])
        age = time.monotonic()-received
        if received < started or not 0 <= age < 1.0:
            return None
        seq = frame["seq"]
        if not isinstance(seq, str) or not seq.isdigit() or not frame["front"]:
            return None
        result = dict(seq=seq, age_ms=round(1000*age), confirmed=int(frame["confirmed"]),
                      people=int(frame["people"]) if frame.get("people") is not None else None)
        if seq != after:
            for view in ("front", "left", "right"):
                result[view] = frame.get(view)
        return result
    except (OSError, ValueError, TypeError, KeyError, OverflowError):
        return None


class LiveFeed:
    def __init__(self, console, ram=RAM):
        self.default = self.map = console
        self.ram = ram
        self.lock = Lock()
        self.session = self.reader = None

    def _select(self):
        # No live video on rehearsal pages or a console pinned to an older run.
        if self.default.demo or self.default.folder is not None:
            return None
        path = self.ram / "session.json"
        if not path.is_file() or path.is_symlink():
            return None
        s = json.loads(path.read_bytes())
        if (not RUN.fullmatch(s["run"]) or not PLAN.fullmatch(s["plan"]) or
                not math.isfinite(s["started"]) or not 0 <= s["started"] <= time.monotonic()):
            return None
        if self.session != s:
            from live_telemetry import LiveTelemetry
            root = self.default.root
            folder, plan = root/s["run"], MAP
            if folder.resolve() != folder or plan.name != s["plan"] or not folder.is_dir():
                return None
            view = (self.default if plan == self.default.plan else
                    type(self.default)(plan, root=root))
            view.route.match(folder, {})
            reader = LiveTelemetry(view.route, folder)
            self.reader, self.map, self.session = reader, view, s
        return s

    def route(self):
        with self.lock:
            return self.map if self._select() else self.default

    def snapshot(self, after=""):
        with self.lock:
            result = dict(state="idle", run=None, seed=None, telemetry=None, camera=None)
            s = self._select()
            if not s:
                return result
            result.update(run=s["run"], seed=s["seed"])
            folder = self.default.root / s["run"]
            if (folder/"result.json").is_file():
                result["state"] = "ended"
                return result
            row = self.reader.read()
            if row is None:
                result["state"] = "starting" if time.monotonic()-s["started"] < 90 else "stale"
            elif 0 <= row["age_ms"] < 1000:
                result.update(state="live", telemetry=row)
            else:
                result["state"] = "stale"
            if result["state"] == "live":
                result["camera"] = current_camera(self.ram/"camera.json", after, s["started"])
            return result
