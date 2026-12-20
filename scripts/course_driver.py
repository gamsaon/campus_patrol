"""WS5 simulation. Track the adjusted path with wheel/IMU, RGB and measured curbs."""

import csv
import json
import os
import time
from collections import deque
from math import atan, atan2, cos, hypot, radians, sin
from pathlib import Path

import cv2
import numpy as np
import rclpy
from ackermann_msgs.msg import AckermannDrive
from motion_watch import MotionWatch, STILL_REASON
from patrol_limits import REACQUIRE_M, SPEED_LIMIT_KMH
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from road_localizer import VisualMap, lamp
from scipy.ndimage import maximum_filter1d
from sensor_msgs.msg import Image, Imu
from signal_stop import SignalStop, read_decision

from paths import PLAN, TRIAL as DIR
LAP_LIMIT_MPS = SPEED_LIMIT_KMH / 3.6


def stamp(msg):
    t = msg.header.stamp
    return t.sec + t.nanosec * 1e-9


def wrap(a):
    return atan2(sin(a), cos(a))


def rotation(q):
    return np.array(
        [
            atan2(2 * (q.y * q.z + q.w * q.x), 1 - 2 * (q.x * q.x + q.y * q.y)),
            np.arcsin(np.clip(2 * (q.w * q.y - q.x * q.z), -1, 1)),
            atan2(2 * (q.x * q.y + q.w * q.z), 1 - 2 * (q.y * q.y + q.z * q.z)),
        ]
    )


def speed_profile(route, lap=False):
    k = maximum_filter1d(abs(route[:, 7]), size=29)
    cap = np.clip(
        np.sqrt(1.48 / np.maximum(k, 0.001)), 2.10, LAP_LIMIT_MPS if lap else 8.4
    )
    cap[:400] = np.minimum(cap[:400], 6.5)
    cap[-430:] = np.minimum(cap[-430:], 4.0)
    # These narrow bends produced the smallest reserves on the first lap.
    # Use the planned rear axle station, not the odometer distance.
    for start, end in [
        (301, 332),
        (1097, 1113),
        (1509, 1522),
        (1866, 1885),
        (1923, 1940),
    ]:
        section = (route[:, 4] >= start) & (route[:, 4] <= end)
        cap[section] = np.minimum(cap[section], 2.75)
    # Repeated loss of feature matches on the banked section.
    bend = (route[:, 4] > 953) & (route[:, 4] < 1070)
    cap[bend] = np.minimum(cap[bend], 4.7)
    if lap:
        # Leave more room at the north-west bend where the first lap
        # approached the grid edge. No traffic-light distances are used.
        curve = (route[:, 4] >= 607) & (route[:, 4] <= 631)
        cap[curve] = np.minimum(cap[curve], 3.1)
    for j in range(len(cap) - 2, -1, -1):
        cap[j] = min(cap[j], (cap[j + 1] ** 2 + 0.236) ** 0.5)
    return cap


def lap_stages(plan, route):
    """Tie the guide's ordered targets to the same lane used by the controller."""
    if not (plan / "lap.json").exists():
        return []
    stages = json.loads((plan / "lap.json").read_text())["stages"]
    points = json.loads((plan / "waypoints.json").read_text())["waypoints"]
    if (
        not stages
        or len(stages) != len(points)
        or stages[-1]["index"] != len(route) - 1
    ):
        raise ValueError("Missing stage or finish")
    lane = np.loadtxt(plan / "course.csv", delimiter=",", skiprows=1)
    arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(lane[:, :2], axis=0), axis=1))]
    previous = 0
    for i, (step, goal) in enumerate(zip(stages, points)):
        j = step["index"]
        if not previous < j < len(route) or (step["turn"] == "stop") != (
            i == len(stages) - 1
        ):
            raise ValueError("Misordered lap or intermediate stop")
        m = route[j, 4]
        x, y, yaw = [np.interp(m, arc, v) for v in lane[:, :3].T]
        error = hypot(
            x + 1.25 * cos(yaw) - goal["x_m"], y + 1.25 * sin(yaw) - goal["y_m"]
        )
        if (
            error > 0.001
            or abs(wrap(yaw - radians(goal["yaw_deg"]))) > 1e-4
            or abs(m - step["plan_m"]) > 0.001
            or abs(route[j, 0] - step["drive_m"]) > 0.001
        ):
            raise ValueError(
                f"Guide step {step['step']} does not match the driving lane"
            )
        previous = j
    return stages


class CourseDriver(Node):
    restart = signal_landmark = None
    obstacle_stop = None
    school = None

    def __init__(self):
        super().__init__("ws5_course_driver")
        self.route = np.load(PLAN / "drive.npy")
        self.batch = os.environ.get("WS5_BATCH") == "1"
        self.stages = lap_stages(PLAN, self.route)
        self.passed = 0
        self.feedback = None
        self.depth = None
        speeds = self.route
        if (PLAN / "boundaries.npy").is_file():
            from boundary_feedback import BoundaryFeedback

            self.feedback = BoundaryFeedback(
                self.route, np.load(PLAN / "boundaries.npy")
            )
            from patrol_depth import PatrolDepth
            self.depth = PatrolDepth(self, DIR, record=not self.batch)
            speeds = self.route.copy()
            speeds[:, 4] = self.feedback.edges[:, 4]
        self.cap = speed_profile(speeds, lap=bool(self.stages))
        self.landmarks = VisualMap(PLAN / "reference.npz")
        self.frame = 0
        self.start = time.monotonic()
        self.T = self.start
        self.speed = self.distance = self.path = self.index = 0
        self.last_camera = self.last_odom = self.last_imu = 0
        self.angles = deque(maxlen=300)
        self.states = deque(maxlen=100)
        self.prev = None
        self.yaw0 = None
        self.pos = np.zeros(2)
        self.yaw = 0.0
        self.corrections = 0
        self.neighbor_fixes = 0
        self.wheel_yaw = 0.0
        self.last_adjustment = np.zeros(2)
        self.accepted_features = None
        self.feature_file = None if self.batch else (DIR / "matches.bin").open("xb", buffering=0)
        # Only --signals enables RGB-D braking on the edited lap. Keep the
        # legacy no-lap controller separate from the new speed limiter.
        self.traffic = None
        if os.environ.get("WS5_SIGNAL_WATCH") == "1":
            if not self.stages or not self.batch or self.depth is None:
                raise ValueError("Signal control requires the RGB-D lap driver")
            self.traffic = SignalStop()
            if self.depth.school_detect:
                from school_zone import SchoolZone
                self.school = SchoolZone()
        self.traffic_stops = []
        if os.environ.get("WS5_OBSTACLES") == "1":
            if self.depth is None or self.depth.obstacles is None or not self.traffic:
                raise ValueError("Obstacle braking requires the depth map and signal driver")
            from obstacle_stop import ObstacleStop
            from restart_check import RestartCheck
            self.obstacle_stop = ObstacleStop()
            self.restart = RestartCheck()
            from signal_landmark import SignalLandmark
            self.signal_landmark = SignalLandmark()
        self.readiness = {}
        self.last_readiness = -10.
        self.depth_fixes = self.hidden_features = 0
        self.match_ms = 0.
        self.color = "disabled" if self.stages else "unknown"
        self.color_time = 0.0
        self.consecutive_green = 0
        self.signals = [] if self.stages else [4.0, 52.3, 298.6, 766.4, 1747.25, 2840.4]
        self.go = False
        self.reason = None
        self.armed = False
        self.image = None
        self.nsignal = 0
        self.next_log = 0.0
        self.next_frame = 0.0
        self.captures = None
        if not self.batch:
            self.captures = (DIR / "captures.csv").open("x", buffering=1)
            self.capture_log = csv.writer(self.captures)
            self.capture_log.writerow(["id", "time", "plan_s", "speed", "color", "mode"])
        # Allow for the 0.4 m brake trigger and measured residual travel.
        self.stop_s = self.stages[-1]["drive_m"] + 0.2 if self.stages else 2903.1
        self.stop_time = None
        self.stuck = None
        self.motion_watch = MotionWatch() if self.batch else None
        self.last_match = 0.0
        self.last_fix = 0.0
        self.last_fix_m = 0.0
        self.lateral_sample = None
        self.lateral_assists = 0
        self.file = (DIR / "drive.csv").open("x", buffering=1)
        self.log = csv.writer(self.file)
        self.log.writerow(
            [
                "time",
                "stamp",
                "s",
                "plan_s",
                "wheel_m",
                "x",
                "y",
                "yaw",
                "speed",
                "cmd",
                "steering",
                "lateral",
                "heading",
                "match",
                "inliers",
                "dx",
                "dy",
                "ref_s",
                "light",
                "gate",
                "mode",
                "odom_x",
                "odom_y",
                "odom_yaw",
                "fix_age_s",
                "applied_x",
                "applied_y",
                "feature_offset",
                "feature_count",
                *(
                    [
                        "edge_offset_m",
                        "edge_source",
                        "edge_bins",
                        "preview_index",
                        "edge_age_s",
                        "edge_stamp_ns",
                        "edge_confirmed",
                        "edge_min_score",
                    ]
                    if self.feedback
                    else []
                ),
                *(["signal_id", "line_plan_m", "bumper_gap_m", "line_samples",
                   "signal_age_s"] if self.traffic else []),
                *(["obstacle_state", "obstacle_gap_m", "pre_obstacle_mps",
                   "obstacle_cap_mps", "obstacle_age_s", "clear_frames", "grid_stamp_ns",
                   "brake_distance_m", "slide_extra_m", "path_cap_mps", "base_mode",
                   "obstacle_wait", "slide_speed_mps"] if self.obstacle_stop else []),
                *(self.school.columns if self.school else []),
                *([*self.restart.columns, "masked_frames", "normalized_matches",
                   "hidden_features", "match_ms"] if self.restart else []),
                *(["landmark_bias_m", "landmark_step_m"] if self.signal_landmark else []),
            ]
        )
        self.publisher = self.create_publisher(AckermannDrive, "/cmd_ackermann", 1)
        camera_qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE)
        for cls, name, f in [
            (Imu, "/imu/data", self.imu),
            (Odometry, "/odom", self.odom),
            (Image, "/camera/image_raw", self.camera),
        ]:
            # The AvSim bridge publishes reliable RGB. Keep only its newest frame.
            self.create_subscription(
                cls, name, f, camera_qos if cls is Image else qos_profile_sensor_data
            )
        self.create_timer(0.04, self.step)

    def imu(self, msg):
        if self.obstacle_stop:
            q = msg.orientation
            acceleration = msg.linear_acceleration.x - 9.81*2*(q.x*q.z-q.w*q.y)
            self.obstacle_stop.slide.sample(time.monotonic(), acceleration)
        h = rotation(msg.orientation)
        if self.yaw0 is None:
            self.yaw0 = h[2]
        h[2] = wrap(h[2] - self.yaw0)
        self.angles.append((stamp(msg), h))
        self.last_imu = time.monotonic()

    def odom(self, msg):
        if not self.angles:
            return
        st = stamp(msg)
        p = msg.pose.pose.position
        v = msg.twist.twist.linear.x
        if not np.isfinite([v, p.x, p.y]).all():
            self.reason = "invalid_odometry"
            return
        _, h = min(reversed(self.angles), key=lambda a: abs(a[0] - st))
        if self.prev is not None:
            t, x, y = self.prev
            if t >= st:
                return
            step = hypot(p.x - x, p.y - y)
            if step > 0.8 + 15 * (st - t) or st - t > 0.65:
                print(
                    "odometry_jump", "dt_s", st - t, "distance_m", step,
                    "from_xy", (x, y), "to_xy", (p.x, p.y), "speed_mps", v,
                    flush=True,
                )
                self.reason = "odometry_jump"
                return
            a = self.yaw + 0.5 * wrap(h[2] - self.yaw)
            self.distance += step
            if self.obstacle_stop:
                step = self.obstacle_stop.slide.displacement(step, v)
            # Preserve raw odometry and actual sliding. Suppress only tiny
            # encoder noise between successive verified stationary samples.
            if (self.restart and self.restart.rest and self.obstacle_stop.last_zero
                    and abs(v) < .05 and self.obstacle_stop.slide.speed < .05
                    and step < .0001):
                step = 0.
            self.pos += (step * cos(h[1])) * np.array([cos(a), sin(a)])
        elif hypot(p.x, p.y) > 0.15 or abs(v) > 0.2:
            self.reason = "nonstationary_spawn"
            return
        self.yaw = h[2]
        self.speed = v
        self.wheel_yaw = rotation(msg.pose.pose.orientation)[2]
        self.prev = (st, p.x, p.y)
        self.last_odom = time.monotonic()
        self.states.append((st, self.pos.copy()))

    def camera_pose(self, st):
        if len(self.states) < 2 or len(self.angles) < 2:
            return None
        ct, pt = min(reversed(self.states), key=lambda p: abs(p[0] - st))
        it, h = min(reversed(self.angles), key=lambda p: abs(p[0] - st))
        if abs(ct - st) > 0.09 or abs(it - st) > 0.06:
            return None
        return pt + self.speed * (st - ct) * np.array([cos(h[2]), sin(h[2])]), h

    def camera(self, msg, *, paired_depth=None):
        now = time.monotonic()
        if msg.encoding != "rgb8" or (msg.height, msg.width) != (480, 640):
            return
        if paired_depth is None:
            self.last_camera = now
            if self.restart and self.restart.needs_depth(
                    self.obstacle_stop, now-self.last_fix if self.path > 3. else 0.):
                # PatrolDepth.poll calls us with that exposure's depth.
                return
        if now - self.last_match < 0.07:
            return
        self.last_match = now
        self.accepted_features = None
        st = stamp(msg)
        if msg.step < 1920 or len(msg.data) != msg.step * 480:
            return
        self.image = (
            np.frombuffer(msg.data, np.uint8)
            .reshape(480, msg.step)[:, :1920]
            .reshape(480, 640, 3)
            .copy()
        )
        if (
            self.nsignal < len(self.signals)
            and self.signals[self.nsignal] - self.path < 25
        ):
            _, color, _, _, _ = lamp(self.image)
            if color != "unknown":
                if now - self.color_time > 0.55:
                    self.consecutive_green = 0
                self.color = color
                self.color_time = now
                self.consecutive_green = (
                    self.consecutive_green + 1 if color == "green" else 0
                )
        pose = self.camera_pose(st)
        if pose is None:
            return
        future, H = pose
        ctrl = self.obstacle_stop
        shoulder = (ctrl is not None and ctrl.observed and
                    (ctrl.shoulder_until is not None or ctrl.shoulder_ramp is not None))
        masked = paired_depth is not None
        occluded = masked or (ctrl is not None and ctrl.observed and now - self.last_fix > .85
                    and (ctrl.contact is not None or ctrl.reacquiring or shoulder))
        corr = self.landmarks.match(
            cv2.cvtColor(self.image, cv2.COLOR_RGB2GRAY),
            future,
            H,
            neighbors=7 if masked or (self.feedback and now - self.last_fix > 0.22) else 1,
            occluded=occluded,
            shoulder=shoulder,
            depth=paired_depth,
            recent_fix=masked and now - self.last_fix <= .65,
        )
        self.match_ms = round((time.monotonic()-now)*1000, 2)
        if self.restart:
            self.hidden_features = self.landmarks.excluded
        if corr is None or self.path < 2:
            if self.restart:
                self.restart.observe(now, st, None, False)
            return
        lateral = np.array([-sin(H[2]), cos(H[2])])
        e = corr @ lateral
        if abs(e) > 0.42 and now - self.last_fix < 0.65:
            if self.restart:
                self.restart.observe(now, st, None, False)
            return
        # A new keyframe may put all landmarks on a different side of the
        # road. Limit the steering disturbance while keeping along-track fixes.
        forward = np.array([cos(H[2]), sin(H[2])])
        quality = np.clip(self.landmarks.stats[0] / 24.0, 0.45, 1.0)
        blend = np.clip((self.speed - 3.0) / 2.0, 0.0, 1.0)
        limit = 0.012 + 0.043 * blend
        along_limit = .087
        school_zone = self.school is not None and self.school.state == "ZONE"
        anchored = self.signal_landmark and now-self.signal_landmark.last_update < .6
        if (shoulder or school_zone or anchored) and self.landmarks.reference_rank > 0:
            # Repeated edges can bias both raw and contrast matches at
            # walking speed. Bound accepted fixes by measured travel while
            # leaving rank-zero search steps independent.
            along_limit = min(along_limit, .02 * max(0., self.distance - self.last_fix_m))
        # A slow turn can leave several independent views reporting the
        # same lateral error. Reuse the existing high-speed step ceiling
        # only with consistent, separated observations while moving.
        if self.landmarks.reference_rank > 0:
            previous = self.lateral_sample
            self.lateral_sample = None
            if abs(e) > .42 and abs(self.speed) > .5 and self.landmarks.stats[0] >= 8:
                ref = self.landmarks.stats[3]
                if previous is not None:
                    distance, station, offset, angle = previous
                    if (.5 <= self.distance-distance <= 9. and abs(ref-station) >= .5
                            and abs(wrap(H[2]-angle)) < .35 and abs(e-offset) <= .15):
                        limit = .055
                        self.lateral_assists += 1
                self.lateral_sample = (self.distance, ref, e, H[2])
        u = np.clip(0.24 * (corr @ forward), -along_limit, along_limit) * forward
        u += np.clip((0.15 + 0.19 * blend) * quality * e, -limit, limit) * lateral
        if self.restart:
            accepted = self.landmarks.reference_rank > 0 and masked
            self.restart.observe(now, st, corr, accepted)
            self.depth_fixes += int(accepted)
            if self.restart.rest and ctrl.last_zero and ctrl.slide.speed < .05 and abs(self.speed) < .05:
                # The same static picture can verify the pose, but may not
                # move it repeatedly while neither the body nor wheels move.
                u[:] = 0.
        self.pos += u
        for t, xy in self.states:
            xy += u
        if self.landmarks.reference_rank == 0:
            # A recovery step is only a new pose hypothesis. Preserve the
            # previous fix age and distance until normal tracking confirms it.
            return
        self.corrections += 1
        self.neighbor_fixes += int(self.landmarks.reference_rank > 1)
        self.last_fix = now
        self.last_fix_m = self.distance
        self.last_adjustment = u
        self.accepted_features = self.landmarks.matched

    def motion(self, speed, steering):
        self.publisher.publish(
            AckermannDrive(speed=min(float(speed), LAP_LIMIT_MPS), steering_angle=float(steering))
        )

    def step(self):
        now = time.monotonic()
        elapsed = now - self.start
        if self.reason:
            return
        fresh = now - min(self.last_odom, self.last_camera, self.last_imu)
        if not self.armed:
            self.motion(0, 0)
            self.readiness = {key: round(now-t, 3) if t else None for key, t in (
                ("odom_age_s", self.last_odom), ("camera_age_s", self.last_camera),
                ("imu_age_s", self.last_imu))}
            self.readiness.update(states=len(self.states), subscribers=self.publisher.get_subscription_count())
            if elapsed-self.last_readiness >= 3. or elapsed > 42:
                print("startup", round(elapsed, 2), self.readiness, flush=True)
                self.last_readiness = elapsed
            if (fresh < .35 and len(self.states) >= 8 and self.readiness["subscribers"] > 0):
                self.armed = True
                self.T = now
                self.last_fix = now
                print("sensors ready", elapsed, flush=True)
            elif elapsed > 42:
                self.reason = "no_sensor_start"
            return
        if (DIR / "stop").exists():
            self.reason = "requested_stop"
            self.motion(0, 0)
            return
        if elapsed > 1490 or fresh > 1.2:
            self.reason = "time_or_sensor_limit"
            self.motion(0, 0)
            return
        # Finish all pose updates before selecting the preview point. Steering,
        # route station, error and the logged pose must use one snapshot.
        observation = None
        if self.feedback:
            observation = self.depth.poll(now, self)
            # A synchronized camera match can be completed inside poll().
            # Evaluate sensor age at the command decision, after that callback.
            now = time.monotonic()
            fresh = now - min(self.last_odom, self.last_camera, self.last_imu)
            elapsed = now-self.start
        packet = read_decision() if self.traffic else None
        if self.signal_landmark:
            gate = (self.traffic.gates[self.traffic.passed]
                    if self.traffic.passed < len(self.traffic.gates) else None)
            bias = self.signal_landmark.update(now, self.prev[0], self.route[self.index, 4],
                                               gate, packet, self.obstacle_stop)
            if bias:
                # Longitudinal map correction only. Unchanged wheel history,
                # signal state, lateral error estimates and match watchdog.
                a = self.route[self.index, 3]
                shift = bias*np.array([cos(a), sin(a)])
                self.pos += shift
                for _, xy in self.states:
                    xy += shift
        lo = max(self.index - 12, 0)
        hi = min(len(self.route), self.index + 65)
        delta = self.route[lo:hi, 1:3] - self.pos
        self.index = int(lo + np.argmin(np.sum(delta**2, axis=1)))
        row = self.route[self.index]
        self.path = row[0]
        if self.stages and self.passed < len(self.stages) - 1:
            step = self.stages[self.passed]
            if self.index >= step["index"]:
                # A via point never requests braking or resets the controller.
                self.passed += 1
                print(
                    "pass",
                    step["step"],
                    step["name"],
                    round(row[4], 1),
                    round(self.speed, 2),
                    flush=True,
                )
        along = self.pos - row[1:3]
        err = along[1] * cos(row[3]) - along[0] * sin(row[3])
        head = wrap(self.yaw - row[3])
        if abs(err) > 1.5 or abs(head) > 1.1:
            self.reason = "route_departure"
            self.motion(0, 0)
            print("depart", self.path, err, head, flush=True)
            return
        v = max(0.0, self.speed)
        length = np.clip(1.18 + 0.34 * v, 1.93, 7.0 if self.stages else 4.5)
        j = min(self.index + int(length * 10), len(self.route) - 1)
        dx, dy = self.route[j, 1:3] - self.pos
        preview = self.route[j]
        if self.stages and j == len(self.route) - 1:
            # Continue the tangent for the steering calculation only. The
            # destination is fixed even when less than one lookahead remains.
            extra = max(0.0, length - (preview[0] - row[0]))
            dx += extra * cos(preview[3])
            dy += extra * sin(preview[3])
        if self.feedback:
            if observation is not None and now - self.last_fix < 0.45:
                self.feedback.observe(*observation)
            bias, source = self.feedback.offset(
                self.index, j, now, now - self.last_fix, err, head
            )
        else:
            # Only the previous plan had a hand-tuned first-turn bias.
            bias = 0.034 * np.exp(-0.5 * ((preview[4] - 327.0) / 3.9) ** 2)
        dx -= bias * sin(preview[3])
        dy += bias * cos(preview[3])
        k = (
            2.0
            * (dy * cos(self.yaw) - dx * sin(self.yaw))
            / max(0.4, dx * dx + dy * dy)
        )
        steer = np.clip(atan(2.5 * k), -radians(35.0), radians(35.0))
        target = self.cap[self.index]
        mode = "drive"
        if self.traffic:
            limit, mode = self.traffic.limit(row[4], now, self.prev[0], self.speed, packet)
            self.color = self.traffic.color
            self.nsignal = self.traffic.passed
            if limit is not None:
                target = min(target, limit)
            if (self.traffic.finishing_stop and abs(self.speed) < .15
                    and self.traffic.number not in self.traffic_stops):
                self.traffic_stops.append(self.traffic.number)
                print("signal stop", self.traffic.number, self.color,
                      "bumper gap", round(self.traffic.gap, 3), flush=True)
        if self.nsignal < len(self.signals):
            line = self.signals[self.nsignal]
            left = line - self.path
            if left < 21.0:
                target = min(target, np.sqrt(2.35 * max(0.1, left - 3.0) + 2.8**2))
                if (
                    now - self.color_time < 0.45
                    and self.consecutive_green >= 2
                    and left < 9.0
                ):
                    self.go = True
                if self.color in ("red", "yellow") and left > max(
                    2.3, 0.17 * v + v * v / 14.0
                ):
                    self.go = False
                if self.go and left < 2.5:
                    print(
                        "green pass",
                        self.nsignal + 1,
                        round(self.path, 1),
                        self.color,
                        flush=True,
                    )
                    self.nsignal += 1
                    self.go = False
                    self.color = "unknown"
                    self.color_time = 0
                    self.consecutive_green = 0
                elif not self.go:
                    target = min(target, np.sqrt(2.15 * max(0.0, left - 4.25)))
                    if left <= 4.35 or self.nsignal == 0:
                        target = 0.0
                        mode = "light"
        if self.path > (self.stop_s - 23 if self.stages else 2880):
            remain = self.stop_s - self.path
            target = min(target, np.sqrt(2.3 * max(0.0, remain - 0.18)))
            if remain < 0.40:
                target = 0.0
                mode = "finish"
                if self.stop_time is None:
                    self.stop_time = now
                if now - self.stop_time > 2.5:
                    if self.stages:
                        self.reason = "end_of_plan"
                    elif self.stop_s < 2919:
                        self.stop_s = min(self.stop_s + 3.0, 2919.15)
                        self.stop_time = None
                    else:
                        self.reason = "end_of_plan"
        missing = now - self.last_fix if self.path > 3.0 else 0.
        visual_lost = missing > 0.85
        if self.path > 3.0:
            blind = self.distance - self.last_fix_m
            if visual_lost or blind > 6.0:
                target = min(target, 2.2)
                mode = "localization_slow"
            if blind > 14.0:
                self.reason = "lost_visual_match"
                self.motion(0, 0)
                return
        # AvSim locks the wheels at zero. Apply hard braking for the original
        # route, light and localization constraints before adding the school cap.
        if v > target + 1.7:
            target = 0.0
            mode = "decelerate"
        if self.school:
            old = self.school.state
            view = observation[0]["school"] if observation is not None else None
            travel = self.distance + (self.obstacle_stop.slide.extra if self.obstacle_stop else 0.)
            limit = self.school.limit(now, self.prev[0], travel, v, view)
            if limit is not None and limit < target:
                target, mode = limit, "school_" + self.school.state.lower()
            if old != self.school.state:
                print("school", self.school.state, "s", round(self.path, 2), "speed",
                      round(v*3.6, 2), "km/h", "evidence", self.school.view, flush=True)
        if fresh > 0.38:
            target = 0.0
            mode = "sensor_hold"
        # The only command publisher is motion(). Preserve steering and all
        # existing stop decisions, including a simultaneous red light.
        ctrl = self.obstacle_stop
        upstream, base_mode = target, mode
        if ctrl is not None:
            old = ctrl.state
            target = ctrl.limit(now, self.prev[0], self.path, v, self.depth.obstacles.latest,
                                upstream, visual_lost=visual_lost)
            if self.path > 3.0:
                missing = ctrl.visual_elapsed(now, self.last_fix, self.distance, self.speed, fresh <= .38)
            if self.restart and self.path > 3.:
                waiting = (old in ("HOLD", "CLEAR", "BRAKE")
                           or (self.traffic and (self.traffic.waiting or self.traffic.latched)))
                limited = self.restart.limit(now, ctrl, self.speed, self.distance+ctrl.slide.extra,
                                             fresh <= .38, target, stop_requested=waiting)
                if limited < target:
                    ctrl.state = "CREEP" if self.restart.reason == "approach" else "REACQUIRE"
                    ctrl.cap = limited
                    ctrl.restarting, ctrl.ramp = True, limited
                    target = limited
            ctrl.observe_command(now, v, target)
            if target < upstream:
                mode = "obstacle_" + ctrl.state.lower()
            if old != ctrl.state:
                print("obstacle", ctrl.state, "s", round(self.path, 2), "gap",
                      None if ctrl.gap is None else round(ctrl.gap, 2), "cmd", round(target, 2),
                      flush=True)
        if self.path > 3.0 and (missing > 7.0 or (ctrl and ctrl.reacquire_m >= REACQUIRE_M)
                                or (self.restart and self.restart.active and self.restart.travel >= REACQUIRE_M)):
            print("visual timeout", "active_s", round(missing, 3), "reacquire_m",
                  round(ctrl.reacquire_m, 3) if ctrl else 0., "restart",
                  self.restart.row() if self.restart else None, flush=True)
            self.reason = "lost_visual_match"
            self.motion(0, 0)
            return
        if self.motion_watch is not None:
            # Raw wheel coordinates avoid mistaking camera corrections for motion.
            self.motion_watch.observe(now, self.prev[1], self.prev[2])
            if (self.traffic and self.traffic.waiting) or (ctrl and ctrl.waiting):
                # Do not exempt missing data or a stale obstacle from the watchdog.
                self.motion_watch.since = now
            if self.motion_watch.expired(now):
                self.reason = STILL_REASON
                self.motion(0, 0)
                return
        elif target > 0.35 and self.distance > 1.0 and v < 0.15:
            if self.stuck is None:
                self.stuck = now
            elif now - self.stuck > 4.5:
                self.reason = "stuck"
                target = 0.0
        else:
            self.stuck = None
        self.motion(target, steer)
        if ctrl or now - self.T >= 0.085:
            # -1 means the count is available but the feature positions were not archived.
            offset = self.feature_file.tell() if self.feature_file is not None else -1
            points = self.accepted_features if now - self.last_fix <= 0.16 else None
            if points is not None and self.feature_file is not None:
                self.feature_file.write(points.astype("<f4").tobytes())
            self.log.writerow(
                [
                    round(elapsed, 3),
                    self.prev[0],
                    self.path,
                    row[4],
                    self.distance,
                    *self.pos,
                    self.yaw,
                    self.speed,
                    target,
                    steer,
                    err,
                    head,
                    self.corrections,
                    *self.landmarks.stats,
                    self.color,
                    self.nsignal,
                    mode,
                    self.prev[1],
                    self.prev[2],
                    self.wheel_yaw,
                    round(now - self.last_fix, 3),
                    *self.last_adjustment,
                    offset,
                    0 if points is None else len(points),
                    *(
                        [
                            bias,
                            source,
                            self.feedback.evidence
                            if source in ("curb", "yellow", "both")
                            else 0,
                            j,
                            round(now - self.feedback.last, 3)
                            if np.isfinite(self.feedback.last)
                            else -1,
                            self.feedback.stamp_ns,
                            self.feedback.confirmed_count,
                            self.feedback.min_score,
                        ]
                        if self.feedback
                        else []
                    ),
                    *([self.traffic.number, self.traffic.line, self.traffic.gap,
                       len(self.traffic.lines), self.traffic.age] if self.traffic else []),
                    *([ctrl.state, ctrl.gap, upstream, ctrl.cap, ctrl.age, ctrl.clear_count,
                       ctrl.last_stamp if ctrl.observed else None, ctrl.brake_m, ctrl.slide.extra,
                       self.cap[self.index], base_mode, int(ctrl.waiting), ctrl.slide.speed]
                      if ctrl else []),
                    *(self.school.log_row() if self.school else []),
                    *([*self.restart.row(), self.landmarks.masked_frames,
                       self.landmarks.normalized_matches, self.hidden_features,
                       self.match_ms] if self.restart else []),
                    *([self.signal_landmark.delta, self.signal_landmark.step]
                      if self.signal_landmark else []),
                ]
            )
            self.T = now
        if now > self.next_log:
            print(
                round(elapsed, 1),
                round(self.path, 1),
                round(v, 1),
                round(target, 1),
                round(err, 3),
                round(head, 3),
                self.corrections,
                self.color,
                mode,
                flush=True,
            )
            self.next_log = now + 3.0
        if self.captures is not None and self.image is not None and now > self.next_frame:
            cv2.imwrite(
                str(DIR / "frames" / f"{self.frame:05d}.jpg"),
                cv2.cvtColor(self.image, cv2.COLOR_RGB2BGR),
            )
            self.next_frame = now + 0.95
            self.capture_log.writerow(
                [self.frame, round(elapsed, 3), row[4], v, self.color, mode]
            )
            self.frame += 1


def main():
    cv2.setNumThreads(1)
    import signal
    from rclpy.signals import SignalHandlerOptions
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    driver = CourseDriver()

    # Keep ROS alive while we send a final zero command and flush the local log.
    def stop(*_):
        driver.reason = driver.reason or "requested_stop"

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    try:
        while rclpy.ok() and driver.reason is None:
            rclpy.spin_once(driver, timeout_sec=0.1)
    finally:
        for _ in range(15):
            driver.motion(0, 0)
            time.sleep(0.04)
        driver.file.close()
        if driver.feature_file is not None:
            driver.feature_file.close()
        if driver.captures is not None:
            driver.captures.close()
        data = {
            "reason": driver.reason,
            "startup": driver.readiness,
            "station_m": driver.path,
            "wheel_m": driver.distance,
            "fixes": driver.corrections,
            "neighbor_fixes": driver.neighbor_fixes,
            "recovery_steps": driver.landmarks.recoveries,
            "contrast_matches": driver.landmarks.contrast_matches,
            "paired_matches": driver.landmarks.paired_matches,
            "frames": driver.frame,
            "recording": "logs_only" if driver.batch else "full",
            "signals": driver.nsignal,
        }
        if driver.stages:
            data["speed_limit_kmh"] = SPEED_LIMIT_KMH
            data["driving_only"] = not driver.signals and driver.traffic is None
            if driver.traffic:
                data["stopped_signals"] = driver.traffic_stops
            if driver.school:
                data["school_zone"] = dict(entries=driver.school.entries,
                                           releases=driver.school.releases,
                                           state=driver.school.state)
            if driver.obstacle_stop:
                data["obstacle_braking"] = True
                data["restart_events"] = driver.restart.count
                data["restart_confirmed"] = driver.restart.confirmed
                data["depth_verified_fixes"] = driver.depth_fixes
                data["normalized_matches"] = driver.landmarks.normalized_matches
                data["depth_supported"] = driver.landmarks.depth_supported
                data["deferred_searches"] = driver.landmarks.deferred_frames
                data["lateral_hypotheses"] = driver.landmarks.lateral_steps
                data["early_pairs"] = driver.landmarks.early_pairs
                data["wide_probes"] = driver.landmarks.wide_probes
                data["lateral_assists"] = driver.lateral_assists
                data["landmark_corrections"] = driver.signal_landmark.count
                data["landmark_net_m"] = driver.signal_landmark.total
                data["obstacle_holds"] = driver.obstacle_stop.stops
                data["visual_wait_excluded_s"] = driver.obstacle_stop.total_paused_s
                data["slide_extra_m"] = driver.obstacle_stop.slide.extra
            data["passed_indices"] = driver.passed
            data["finish_index"] = driver.stages[-1]["index"]
        if driver.depth:
            data["depth"] = driver.depth.close()
        (DIR / "result.tmp").write_text(json.dumps(data, indent=2))
        (DIR / "result.tmp").replace(DIR / "result.json")
        print(data, flush=True)
        driver.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
