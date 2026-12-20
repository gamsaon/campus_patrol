"""Time-matched, depth-gated curb observations for the WS5 patrol."""
import csv
import os
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from paths import RAM

import cv2
import numpy as np
from scipy.spatial import cKDTree
from road_overlay import detect
from vision_lab.contracts import CameraModel
from vision_lab.depth_curb import decode_depth, detect_depth_curbs
from vision_lab.perception_geometry import ground_to_image, suggest_rgb_curbs

VIEWS = ("front", "left", "right")
WEIGHTS = (0.70, 0.20, 0.10)
THRESHOLD = 0.75
MAX_SKEW_NS = 20_000_000   # between cameras only, never within a camera
MAX_AGE = 0.20
EMPTY = np.empty((0, 2), np.float32)
# The isolated container's tmpfs is shared with the optional live viewer.
PREVIEW_REQUEST = (RAM / "ws5_preview_requested")
PREVIEW = (RAM / "ws5_preview.npz")
SIGNAL_INPUT = (RAM / "ws5_signal_input.npz")
MIN_VALID = 5
SPREAD_MM = 500


def box_depth(depth_mm, box):
    """Sample optical Z at a light or pedestrian box centre in the matched frame."""
    x0, y0, x1, y1 = box
    u, v = (x0 + x1) // 2, (y0 + y1) // 2
    patch = depth_mm[max(0, v-1):v+2, max(0, u-1):u+2]
    valid = patch[patch > 0]
    sample = dict(uv=[u, v], z_m=None, valid=len(valid), reasons=[])
    if len(valid) < MIN_VALID:
        sample["reasons"].append("missing")
    else:
        sample["spread_mm"] = int(np.ptp(valid))
        sample["z_m"] = float(np.median(valid)) / 1000
        if sample["spread_mm"] > SPREAD_MM:
            sample["reasons"].append("mixed")
    return sample


def camera_model(view, k):
    side = {"front": 0, "left": 1, "right": -1}[view]
    w = 320 if side else 640
    return CameraModel(*k, w, w * 3 // 4, 1.525, np.deg2rad(5),
                       0. if side else 1.4, side * .95, side * np.pi / 2)


def transform(points, pose):
    """Vehicle centre XY to the driver's rear-axle reference frame."""
    x, y, yaw = pose
    c, s = np.cos(yaw), np.sin(yaw)
    return (points + [1.25, 0.]) @ np.array([[c, s], [-s, c]]) + [x, y]


def near(query, reference, radius):
    if reference is None or not len(reference):
        return np.zeros(len(query), bool)
    return cKDTree(reference).query(query, distance_upper_bound=radius)[0] < radius


class DepthJudge:
    """History can increase confidence only for another measured step."""
    def __init__(self):
        self.history = {}

    def evaluate(self, view, stamp, pose, rgb, depth, k):
        camera = camera_model(view, k)
        if view == "front":
            _, yellow, hints, pixels = detect(rgb, k)
        else:
            yellow = None
            hints = suggest_rgb_curbs(rgb[:, :, ::-1].copy(), camera, far_m=7.)
            pixels = np.column_stack(ground_to_image(camera, *hints.T))
        measurement = detect_depth_curbs(
            depth, camera, curb_candidates=hints, include_observed=True, measure_steps=True
        )
        points = measurement.contacts
        metrics = measurement.measurements
        if metrics is None:
            metrics = np.empty((0, 3), np.float32)
        step, quality, low = metrics.T
        previous, old_xy = self.history.get(view, (-1., EMPTY))
        world = transform(points, pose)
        repeated = near(world, old_xy if 0 < stamp - previous <= .30 else EMPTY, .23)
        if stamp > previous:
            self.history[view] = (stamp, world)
        rgb_match = near(points, hints, .22)
        score = WEIGHTS[0]*quality + WEIGHTS[1]*repeated + WEIGHTS[2]*rgb_match
        passed = (score >= THRESHOLD) & (step >= .06) & (step <= .28)
        # Preserve the true measured contact XY, never replace it by a colour edge.
        good = points[passed]
        uv = np.column_stack(ground_to_image(camera, *good.T, ground_z=low[passed]))
        close = near(hints, good, .18)
        missing = ~near(hints, measurement.observed, .23)
        if len(pixels):
            u, v = np.rint(pixels).astype(int).T
            raw = depth[v.clip(0, camera.height-1), u.clip(0, camera.width-1)]
            missing |= ~np.isfinite(raw) | (raw < .35) | (raw > 20.)
        pending = missing & ~close
        candidates = ~missing & ~close
        # The last two columns identify motion-aligned and colour support.
        evidence = np.column_stack((points, step, quality, repeated, rgb_match, score, passed))
        report = dict(confirmed=good, candidates=hints[candidates], pending=hints[pending],
                      confirmed_uv=uv, candidates_uv=pixels[candidates], pending_uv=pixels[pending],
                      evidence=evidence, rgb_count=len(hints))
        return report, yellow


def stamp_ns(msg):
    return msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec


class PairBuffer:
    """Match each view by exact exposure, bound the wait for missing depth."""
    def __init__(self, require_depth=False):
        self.require_depth = require_depth
        self.queues = {view: OrderedDict() for view in VIEWS}
        self.last = -1

    def add(self, view, key, msg, now):
        t = stamp_ns(msg)
        if t <= 0 or (view == "front" and t <= self.last):
            return
        queue = self.queues[view]
        item = queue.setdefault(t, {"received": now})
        item[key] = msg
        if len(queue) > 6:
            queue.popitem(last=False)

    def take(self, now):
        def ready(item):
            return "rgb" in item and "info" in item

        front = self.queues["front"]
        # When braking is active, never consume an RGB-only exposure while
        # its exact depth can still arrive. Do not substitute neighbouring frames.
        keys = [t for t, item in front.items() if ready(item) and
                ("depth" in item or (not self.require_depth and now - item["received"] >= .065))]
        if not keys:
            return None
        t = max(keys)
        item = front[t]
        batch = {"front": (t, item)}
        for view in VIEWS[1:]:
            queue = self.queues[view]
            choices = [u for u, v in queue.items() if abs(t-u) <= MAX_SKEW_NS and
                       ready(v) and "depth" in v]
            if choices:
                u = min(choices, key=lambda u: abs(t-u))
                batch[view] = (u, queue[u])
        if len(batch) < 3 and now - item["received"] < .035:
            return None
        self.last = t
        for view, q in self.queues.items():
            for u in list(q):
                if u <= batch.get(view, (t - MAX_SKEW_NS,))[0]:
                    del q[u]
        return batch if now - item["received"] <= MAX_AGE else None


def decode(view, group):
    image, info = group["rgb"], group["info"]
    k = np.array([info.k[i] for i in (0, 4, 2, 5)], dtype=float)
    camera = camera_model(view, k)
    w, h = camera.width, camera.height
    if (image.encoding != "rgb8" or image.step < w*3 or len(image.data) < h*image.step
            or not np.isfinite(k).all() or min(k[:2]) <= 0
            or any((m.width, m.height) != (w, h) for m in (info, image))
            or image.header.frame_id != info.header.frame_id):
        return None
    rgb = np.ndarray((h, w, 3), np.uint8, buffer=image.data, strides=(image.step, 3, 1))
    msg = group.get("depth")
    depth = None
    if msg is not None and msg.header.frame_id == image.header.frame_id:
        depth = decode_depth(msg, camera)
    valid = depth is not None
    if not valid:
        depth = np.zeros((h, w), np.float32)
    return rgb, depth, k, valid


def publish_preview(output, station, matches, signal_received=None, *, live_received=None):
    """Replace one RAM-only display frame without exposing a partially written frame."""
    fields = {"station": station, "features": matches if matches is not None else np.empty((0, 3))}
    for view, values in output.items():
        keys = ("pose", "confirmed", "pending", "candidates")
        if view == "front":
            keys += ("stamp_ns", "rgb", "k", "yellow", "confirmed_uv", "pending_uv", "candidates_uv")
        elif signal_received is not None and "rgb" in values and "depth_mm" in values:
            keys += ("stamp_ns", "rgb", "k", "valid", "depth_mm")
        elif (live_received is not None or os.getenv("WS5_LIVE") == "1") and "rgb" in values:
            keys += ("stamp_ns", "rgb", "valid")
        for key in keys:
            fields[view + "_" + key] = values[key]
    if signal_received is not None:
        fields.update(received=signal_received, front_valid=output["front"]["valid"],
                      front_depth_mm=output["front"]["depth_mm"])
    elif live_received is not None:
        fields["received"] = live_received
    write_preview(PREVIEW if signal_received is None else SIGNAL_INPUT, fields)


def write_preview(destination, fields):
    temp = destination.with_suffix(".tmp")
    with temp.open("wb") as stream:
        np.savez(stream, **fields)
    temp.replace(destination)


class PatrolDepth:
    """One in-flight perception batch. The steering timer never waits on OpenCV or disk."""
    def __init__(self, node, trial, *, record=True):
        from sensor_msgs.msg import CameraInfo, Image
        from rclpy.qos import QoSProfile, ReliabilityPolicy
        # One DDS sample per topic. PairBuffer separately matches identical time stamps.
        camera_qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE)
        self.buffer = PairBuffer(require_depth=os.environ.get("WS5_OBSTACLES") == "1")
        self.judge = DepthJudge()
        self.work = ThreadPoolExecutor(max_workers=1)
        self.writer = ThreadPoolExecutor(max_workers=1)
        self.job = self.saving = None
        self.started = self.saved = -1.
        self.count = self.archived = self.stale = 0
        self.record = record
        self.signal_watch = not record and os.environ.get("WS5_SIGNAL_WATCH") == "1"
        self.people = self.signal_watch and os.environ.get("WS5_PEOPLE") == "1"
        self.school_detect = None
        if self.signal_watch and os.environ.get("WS5_MISSIONS") == "1":
            from school_zone import detect as detect_school
            self.school_detect = detect_school
        self.obstacles = None
        if self.buffer.require_depth:
            from obstacle_map import ObstacleMap
            self.obstacles = ObstacleMap(node, Path(trial))
        if record:
            self.folder = Path(trial) / "depth_frames"
            self.folder.mkdir()
            self.index = (self.folder.parent / "depth_frames.csv").open("x", buffering=1)
            self.log = csv.writer(self.index)
            self.log.writerow(["time", "id", "plan_s", "stamp_ns", "latency_s", "front",
                               "left", "right", "candidate", "pending", "depth_valid"])
        for view in VIEWS:
            prefix = "/camera/" + ("" if view == "front" else view + "/")
            for kind, cls, topic in (("rgb", Image, "image_raw"), ("info", CameraInfo, "camera_info"),
                                     ("depth", Image, "depth/image_raw")):
                node.create_subscription(cls, prefix + topic,
                    lambda msg, v=view, k=kind: self.buffer.add(v, k, msg, time.monotonic()),
                    camera_qos)

    def process(self, batch, poses):
        output = {}
        for view, (key, group) in batch.items():
            decoded = decode(view, group)
            if decoded is None or view not in poses:
                continue
            rgb, depth, k, valid = decoded
            pose = poses[view]
            result, yellow = self.judge.evaluate(view, key * 1e-9, pose, rgb, depth, k)
            result.update(stamp_ns=key, k=k, pose=pose, valid=valid)
            if self.record or self.people or (self.signal_watch and view == "front"):
                result["depth_mm"] = np.rint(depth * 1000).astype(np.uint16)
            if self.record or self.people or view == "front" or os.getenv("WS5_LIVE") == "1":
                result["rgb"] = rgb
            if view == "front":
                result["yellow"] = yellow
                if self.school_detect:
                    result["school"] = self.school_detect(
                        rgb, result["depth_mm"] if valid else None, k, key)
            output[view] = result
        return output

    def _save(self, seq, record, output, received=None):
        if received is not None and os.getenv("WS5_LIVE") == "1":
            # The archive writer is independent of the speed/steering timer.
            publish_preview(output, record[2], None, live_received=received)
        fields = {view + "_" + name: values
                  for view, result in output.items() for name, values in result.items()}
        np.savez_compressed(self.folder / f"{seq:05d}.npz", **fields)
        # Publish the offset only after the archive is closed.
        self.log.writerow(record)

    def poll(self, now, driver):
        ready = None
        if self.job is not None and self.job.done():
            observations = self.job.result()
            self.job = None
            front = observations.get("front")
            delay = now - self.received
            if front is None or delay > MAX_AGE:
                self.stale += 1
            else:
                self.count += 1
                ready = (front, self.path_index, self.received)
                if self.saving is not None and self.saving.done():
                    self.saving.result()
                    self.saving = None
                due = self.saving is None and (self.signal_watch or self.received - self.saved >= .18)
                if due and self.record:
                    self.saved = self.received
                    seq = self.archived
                    self.archived += 1
                    counts = [len(observations[v]["confirmed"]) if v in observations else -1
                              for v in VIEWS]
                    record = [round(self.received-driver.start, 4), seq,
                              driver.route[self.path_index, 4], front["stamp_ns"], round(delay, 4),
                              *counts, len(front["candidates"]), len(front["pending"]),
                              int(front["valid"])]
                    self.saving = self.writer.submit(self._save, seq, record, observations, self.received)
                elif due and (self.signal_watch or PREVIEW_REQUEST.is_file()):
                    self.saved = self.received
                    features = driver.accepted_features if now - driver.last_fix <= .16 else None
                    self.saving = self.writer.submit(
                        publish_preview, observations, driver.route[self.path_index, 4], features,
                        self.received if self.signal_watch else None,
                        live_received=self.received if os.getenv("WS5_LIVE") == "1" else None
                    )
        if self.job is None and now - self.started >= .095:
            batch = self.buffer.take(now)
            if batch:
                check = getattr(driver, "restart", None)
                if check and check.needs_depth(
                        driver.obstacle_stop, now-driver.last_fix if driver.path > 3. else 0.):
                    # Use the already synchronized front triple for the motion
                    # mask. Never substitute the previous depth for today's RGB.
                    _, images = batch["front"]
                    decoded = decode("front", images)
                    if decoded is not None and decoded[3]:
                        driver.camera(images["rgb"], paired_depth=decoded[1])
                poses = {}
                for view, (key, _) in batch.items():
                    point = driver.camera_pose(key * 1e-9)
                    if point is not None:
                        pos, angles = point
                        poses[view] = np.array([*pos, angles[2]])
                if "front" in poses:
                    self.received = batch["front"][1]["received"]
                    self.started = now
                    self.path_index = driver.index
                    self.job = self.work.submit(self.process, batch, poses)
                    if self.obstacles is not None:
                        self.obstacles.submit(batch, poses, self.path_index, self.received)
        return ready

    def close(self):
        self.work.shutdown(wait=True)
        self.writer.shutdown(wait=True)
        if self.record:
            self.index.close()
        else:
            PREVIEW.unlink(missing_ok=True)
        if self.job is not None:
            self.job.result()
        if self.saving is not None:
            self.saving.result()
        stats = {"processed": self.count, "saved": self.archived, "stale": self.stale,
                 "weights": WEIGHTS, "threshold": THRESHOLD}
        if self.obstacles is not None:
            self.obstacles.close()
            stats["obstacle_grids"] = self.obstacles.count
        return stats
