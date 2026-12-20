"""Read WS5 run directories as the durable patrol journal, even while no UI is open."""
from collections import Counter, deque
import csv
from datetime import datetime, timezone
import fcntl
from functools import lru_cache
import hashlib
import json
from math import cos, sin, isfinite
import os
from pathlib import Path
import re
from statistics import median
import time
from urllib.parse import quote

import numpy as np


STATES = ("접수", "현장 확인", "조치 완료", "오탐")
INVALID = (ValueError, KeyError, TypeError, OSError, IndexError, OverflowError, AttributeError)


def read_json(path):
    return json.loads(path.read_text()) if path.is_file() else {}


def timestamp(text):
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00")).astimezone(timezone.utc).isoformat()
    except ValueError:
        # Do not invent a wall-clock time for older relative time labels.
        return ""


def start_time(folder):
    try:
        dt = datetime.strptime(folder.name, "signal_stop_%Y%m%d_%H%M%S")
        return dt.astimezone(timezone.utc).isoformat()
    except ValueError:
        return datetime.fromtimestamp(folder.stat().st_mtime, tz=timezone.utc).isoformat()


def drive_tail(path):
    """Read only the last complete control sample of an ongoing drive."""
    if not path.is_file():
        return None
    with path.open("rb") as f:
        f.seek(max(0, path.stat().st_size-8192))
        for line in reversed(f.read().split(b"\n")[:-1]):
            try:
                distance = float(line.split(b",", 3)[2])
                if isfinite(distance):
                    return round(distance, 1)
            except (IndexError, ValueError):
                continue
    return None


def describe_run(folder, events, demo, brake_coverage=False):
    result = read_json(folder / "result.json")
    drive = folder / "drive.csv"
    distance = result.get("station_m")
    if distance is None:
        distance = drive_tail(drive)
    reasons = {"stationary_20s": "20초 정차", "lost_visual_match": "위치 추정 중단",
               "requested_stop": "종료 요청", "no_sensor_start": "센서 준비 실패",
               "odometry_jump": "이동량 이상", "timeout": "시간 초과", "quit": "중도 종료"}
    reason = result.get("reason")
    if result:
        state = "중단" if reason in reasons else "종료"
    elif drive.exists() and time.time()-drive.stat().st_mtime < 10:
        state = "주행 중"
    else:
        state = "기록"
    info = []
    if reason in reasons:
        info.append(reasons[reason])
    if "stopped_signals" in result:
        info.append(f'신호 정차 {len(result["stopped_signals"])}회')
    if "entries" in result.get("school_zone", {}):
        info.append(f'보호구역 {result["school_zone"]["entries"]}회')
    if "obstacle_holds" in result:
        info.append(f'장애물 대기 {result["obstacle_holds"]}회')
    # A depth-only brake is useful even if no person could be confirmed.
    console = folder / "console.txt"
    if console.is_file():
        positions = re.findall(r"^obstacle BRAKE s ([0-9]+(?:\.[0-9]+)?) gap .*\n",
                               console.read_text(errors="replace"), re.MULTILINE)
        if positions:
            recent = ", ".join(positions[-4:])+" m"
            info.append(f"장애물 제동 {len(positions)}회 ({'최근 ' if len(positions)>4 else ''}{recent})")
    coverage = []
    if (folder / "alerts.jsonl").exists():
        coverage.append("보행자")
    if (folder / "cone_events.json").exists():
        coverage.append("라바콘")
    if brake_coverage:
        coverage.append("앞차 급정거 의심")
    return dict(id=folder.name, seed=None,
                state=state, started_at=start_time(folder), distance_m=distance,
                summary=" · ".join(info), coverage=" · ".join(coverage) or "사건 관측 기록 없음",
                count=len(events))


class LeadBrake:
    """One observer per run. Track forward motion in drive metres, never ego gap rate."""
    def __init__(self):
        self.samples = deque()
        self.moving = deque()
        self.active = None
        self.events = []

    def observe(self, stamp, station, gap):
        t = stamp / 1e9
        if self.active is not None:
            # A single displaced grid return need not end a continuous stop.
            if 0 < t-self.active["end"] <= .4:
                if abs(station-self.active["contact"]) <= .65:
                    self.active["end"] = t
                    self.active["gap_m"] = min(gap, self.active["gap_m"])
                    self.active["hits"] += 1
                return
            self.active = None
        if self.samples:
            previous, pos, _ = self.samples[-1]
            dt = t - previous
            # Never splice separate tracks or interpret a pose jump as braking.
            if not (0 < dt <= .4 and -.45 <= station-pos <= .35+8*dt):
                self.samples.clear()
                self.moving.clear()
        self.samples.append((t, station, gap))
        while t-self.samples[0][0] > .85:
            self.samples.popleft()
        start = self.samples[0][0]
        if len(self.samples) < 5 or t-start < .55:
            return
        # Fit speed over multiple observations to suppress 20 cm grid steps.
        positions = [p for _, p, _ in self.samples]
        mean_t = sum(a-start for a, _, _ in self.samples)/len(positions)
        dt = [a-start-mean_t for a, _, _ in self.samples]
        speed = sum(d*(p-station) for d, p in zip(dt, positions))/sum(d*d for d in dt)
        while self.moving and t-self.moving[0][0] > 1.65:
            self.moving.popleft()
        if 2.5 <= speed <= 8. and positions[-1]-positions[0] >= 1.3:
            self.moving.append((t, speed))
        elif self.moving and abs(speed) <= .55 and max(positions)-min(positions) <= .40:
            self.active = dict(contact=median(positions), start=start, end=t,
                               gap_m=min(g for _, _, g in self.samples), hits=len(self.samples),
                               speed_before_mps=round(max(v for _, v in self.moving), 2),
                               speed_after_mps=round(max(0., speed), 2))
            self.events.append(self.active)
            self.samples.clear()
            self.moving.clear()


@lru_cache(maxsize=192)
def brake_observations(path, version):
    """Cache finished logs. An append changes version, even during a live run."""
    tracker = LeadBrake()
    with path.open("rb") as stream:
        # Rows are numeric and single-line. Ignore the writer's incomplete tail.
        lines = (line.decode("utf-8", errors="replace") for line in stream if line.endswith(b"\n"))
        reader = csv.reader(lines)
        fields = next(reader, [])
        if not {"stamp_ns", "sedans", "path_cells", "contact_s_m", "first_hit_m",
                "shoulder_gap_m", "parked_s_m", "crossing_control"} <= set(fields):
            return None
        car_index = fields.index("sedans")
        for values in reader:
            if len(values) != len(fields) or values[car_index] != "1":
                continue
            row = dict(zip(fields, values))
            # The log has a car count, not an object ID. Reject ambiguous overlap
            # with a shoulder car, a cone, or a pedestrian's predicted contact.
            if (row["shoulder_gap_m"] or row["parked_s_m"] or row["crossing_control"] != "0"
                    or row.get("yield_reason") or row.get("person_hints", "0") != "0"
                    or row.get("cone_count", "0") != "0"):
                continue
            try:
                stamp = int(row["stamp_ns"])
                station, gap = float(row["contact_s_m"]), float(row["first_hit_m"])
                if (0 < stamp < 2**63 and isfinite(station) and 0 <= gap <= 15
                        and int(row["path_cells"]) >= 3):
                    tracker.observe(stamp, station, gap)
            except (ValueError, OverflowError):
                continue
    return tracker.events


class Route:
    def __init__(self, plan):
        self.digest = hashlib.sha256((plan / "course.csv").read_bytes()).hexdigest()
        self.lane = np.loadtxt(plan / "course.csv", delimiter=",", skiprows=1)
        self.arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(self.lane[:, :2], axis=0), axis=1))]
        self.drive = np.load(plan / "drive.npy")
        self.drive_hash = hashlib.sha256((plan / "drive.npy").read_bytes()).hexdigest()
        self.stages = read_json(plan / "lap.json")["stages"]

    def match(self, folder, cones):
        # Older pedestrian logs have no embedded map digest. Only place them
        # using the matching drive and course from the run's original manifest.
        hashes = {}
        manifest = folder / "inputs.sha256"
        if manifest.is_file():
            for line in manifest.read_text().splitlines():
                fields = line.split(maxsplit=1)
                if len(fields) == 2:
                    hashes[Path(fields[1]).name] = fields[0]
        if cones and cones.get("course_sha256") != self.digest:
            raise ValueError("라바콘 관측과 지도가 다릅니다.")
        if (hashes.get("course.csv", self.digest if cones else None) != self.digest or
                hashes.get("drive.npy", self.drive_hash) != self.drive_hash):
            raise ValueError("회차의 순찰 경로가 다릅니다.")
        if (folder / "alerts.jsonl").is_file() and "drive.npy" not in hashes:
            raise ValueError("보행자 관측의 경로를 확인할 수 없습니다.")
        return hashes.get("drive.npy") == self.drive_hash and hashes.get("course.csv") == self.digest

    def location(self, station, side):
        # obstacle_motion projects each contact onto the *front bumper* sweep.
        # Convert the corresponding rear axle drive station to the edited map.
        if not -1 <= station <= self.drive[-1, 0]+1 or not abs(side) <= 6:
            raise ValueError("Out of map range")
        s = np.interp(station, self.drive[:, 0], self.drive[:, 4])
        x, y, yaw = (np.interp(s, self.arc, col) for col in self.lane[:, :3].T)
        px = float(x+3.30*cos(yaw)-side*sin(yaw))
        py = float(y+3.30*sin(yaw)+side*cos(yaw))
        lo, hi = np.searchsorted(self.arc, [s-3., s+7.])
        pos = lo+np.linalg.norm(self.lane[lo:hi, 3:5]-[px, py], axis=1).argmin()
        plan_s = min(float(self.arc[pos]), self.stages[-1]["plan_m"])
        stage = next(a for a in self.stages if a["plan_m"] >= plan_s)
        return dict(station_m=round(plan_s, 2), x_m=round(px, 3), y_m=round(py, 3),
                    segment=f'{stage["step"]} · {stage["name"]} 방면')

    def pedestrians(self, path):
        """Keep one incident per active alarm. A watch or a clear is not a new alarm."""
        incidents, last = {}, {}
        if not path.is_file():
            return []
        with path.open("rb") as stream:
            for line in stream:
                if not line.endswith(b"\n"):
                    break
                try:
                    sample = json.loads(line)
                    if sample.get("state") != "active":
                        continue
                    key = f'P{int(sample["event"]):03d}'
                    stamp = int(sample["stamp_ns"])
                    if stamp <= last.get(key, 0):
                        continue
                    at = sample.get("seen_at")
                    seen = timestamp(at) if at else datetime.fromtimestamp(
                        stamp/1e9, tz=timezone.utc).isoformat()
                    gap = float(sample["gap_m"])
                    if not isfinite(gap):
                        continue
                    if key not in incidents:
                        position = self.location(float(sample["station_m"]), float(sample["side_m"]))
                        incidents[key] = dict(id=key, kind="pedestrian", context="unknown",
                                              first_seen=seen, hits=0, confidence=None, sudden=False,
                                              gap_m=gap, **position)
                    event = incidents[key]
                    last[key] = stamp
                    # A clear marking observed later is stronger than suspected jaywalking.
                    if sample.get("context") == "crosswalk":
                        event["context"] = "crosswalk"
                    elif sample.get("context") == "possible_jaywalk" and event["context"] == "unknown":
                        event["context"] = "possible_jaywalk"
                    event["sudden"] |= bool(sample.get("sudden"))
                    event.update(last_seen=seen, gap_m=min(gap, event["gap_m"]), hits=event["hits"]+1)
                except INVALID:
                    continue
        return list(incidents.values())

    def lead_brakes(self, path):
        if path.is_symlink() or not path.is_file():
            return None
        try:
            stat = path.stat()
            data = brake_observations(path, (stat.st_ino, stat.st_size, stat.st_mtime_ns))
        except (OSError, csv.Error):
            return None
        if data is None:
            return None
        events = []
        for i, row in enumerate(data, 1):
            try:
                position = self.location(row["contact"], 0.)
            except INVALID:
                continue
            events.append(dict(id=f"V{i:03d}", kind="lead_brake", context="lead_brake",
                               first_seen=datetime.fromtimestamp(row["start"], timezone.utc).isoformat(),
                               last_seen=datetime.fromtimestamp(row["end"], timezone.utc).isoformat(),
                               hits=row["hits"], gap_m=row["gap_m"], confidence=None, sudden=False,
                               speed_before_mps=row["speed_before_mps"],
                               speed_after_mps=row["speed_after_mps"], **position))
        return events


def photo_path(folder, key):
    if not re.fullmatch(r"[PC][0-9]{3,12}", key):
        raise ValueError("Invalid event ID")
    area = folder / "incident_photos"
    photo = area / (key+".jpg")
    if not area.is_symlink() and not photo.is_symlink() and photo.is_file():
        return photo
    return None


def statuses(folder):
    return {**read_json(folder / "cone_status.json"), **read_json(folder / "patrol_status.json")}


def save_status(folder, key, state):
    """Lock per run and preserve earlier operator decisions during observer writes."""
    with (folder / "patrol_status.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        decisions = statuses(folder)
        decisions[key] = dict(status=state, updated_at=datetime.now(timezone.utc).isoformat())
        target = folder / "patrol_status.json"
        tmp = target.with_suffix(".tmp")
        with tmp.open("w") as stream:
            json.dump(decisions, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        tmp.replace(target)


class Journal:
    """Each run owns its inputs and decisions. Rebuild the list without copying logs."""
    def __init__(self, plan, root, folder=None, demo=False):
        self.route = Route(plan)
        self.root, self.folder, self.demo = root, folder, demo
        self.name = folder.name if folder else ("관제 연습" if demo else "누적 순찰 기록")
        if folder:
            self.read_run(folder)

    def folders(self):
        if self.folder:
            return [self.folder]
        return sorted((p for p in self.root.glob("signal_stop_*")
                       if not p.is_symlink() and p.is_dir() and
                       any((p / f).is_file() for f in ("cone_events.json", "alerts.jsonl",
                                                       "drive.csv", "result.json"))), reverse=True)

    def read_run(self, folder):
        return self._run_with_coverage(folder)[0]

    def _run_with_coverage(self, folder):
        cones = read_json(folder / "cone_events.json")
        matched = self.route.match(folder, cones)
        events = [dict(e, kind="cone", first_seen=timestamp(e["first_seen"]),
                       last_seen=timestamp(e["last_seen"])) for e in cones.get("events", [])]
        events.extend(self.route.pedestrians(folder / "alerts.jsonl"))
        brakes = self.route.lead_brakes(folder / "obstacles.csv") if matched else None
        events.extend(brakes or ())
        changes = statuses(folder)
        for e in events:
            key = e["id"]
            if any(not isfinite(e[field]) for field in ("station_m", "x_m", "y_m")):
                raise ValueError("Invalid coordinates")
            e["run"] = folder.name
            e["key"] = folder.name+"/"+key
            e["status"] = changes.get(key, {}).get("status", "접수")
            e["photo_url"] = (f"/photo/{quote(folder.name, safe='')}/{key}.jpg"
                              if e["kind"] != "lead_brake" and photo_path(folder, key) else None)
        return events, brakes is not None

    def snapshot(self):
        runs, events, skipped = [], [], 0
        for folder in self.folders():
            try:
                items, brake_coverage = self._run_with_coverage(folder)
                summary = describe_run(folder, items, self.demo, brake_coverage)
                json.dumps((summary, items), allow_nan=False)
            except INVALID:
                if self.folder:
                    raise
                skipped += 1
                continue
            runs.append(summary)
            events.extend(items)
        events.sort(key=lambda e: e["last_seen"], reverse=True)
        return dict(trial=self.name, demo=self.demo, events=events, runs=runs, skipped=skipped,
                    incident_kinds=["cone", "pedestrian", "lead_brake"])

    def change(self, record):
        if not isinstance(record, dict) or record.get("status") not in STATES:
            raise ValueError("Invalid status")
        if self.folder and set(record) == {"id", "status"}:
            record = dict(record, run=self.folder.name)
        if set(record) != {"run", "id", "status"}:
            raise ValueError("Run ID required")
        for folder in self.folders():
            if folder.name == record["run"]:
                if any(e["id"] == record["id"] for e in self.read_run(folder)):
                    save_status(folder, record["id"], record["status"])
                    return
                break
        raise ValueError("Unknown run or event")

    def photo(self, url):
        # Do not resolve a filename from an HTTP request. Match generated URLs only.
        for folder in self.folders():
            if url.startswith(f"/photo/{quote(folder.name, safe='')}/"):
                for event in self.read_run(folder):
                    if url == event["photo_url"]:
                        path = photo_path(folder, event["id"])
                        if path and path.stat().st_size <= 2_000_000:
                            data = path.read_bytes()
                            if data.startswith(b"\xff\xd8") and data.endswith(b"\xff\xd9"):
                                return data
                break
        return None
