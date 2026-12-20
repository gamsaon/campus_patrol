"""Depth -> Nav2 VoxelLayer -> observed map and footprint checks for WS5."""
import csv
import os
import time
from concurrent.futures import ThreadPoolExecutor
from math import cos, sin
from pathlib import Path
from paths import PLAN

import numpy as np

from patrol_depth import MAX_SKEW_NS, VIEWS, camera_model, decode
from obstacle_stop import Observation
from obstacle_motion import ConeApproach, CrossingTracker, ShoulderTracker, cone_returns, sedan_returns
from patrol_limits import CLEAR_FRAMES, GRID_TIMEOUT_S, STOP_GAP_M, YIELD_GAP_M
from pedestrian_yield import WalkGuard, person_observation, zebra
from patrol_alert import WarningOutput, beacon
from vision_lab.depth_curb import _camera_points

MAX_AGE = GRID_TIMEOUT_S
HALF_LENGTH, HALF_WIDTH, REAR_TO_CENTRE = 2.05, .875, 1.25
LOOKAHEAD_M = 15.


def stop_target(first_hit_m, gap_m=STOP_GAP_M):
    """Signed travel to the target at exposure. The swept body includes the bumper."""
    return None if first_hit_m is None else first_hit_m - gap_m


def road_visible(floor, check_xy=None):
    """Demand measured road ahead and around the last conflict, never just no points."""
    x, y = floor.T
    if np.count_nonzero((x > 2.6) & (x < 5.5) & (abs(y) < .8)) < 6:
        return False
    if check_xy is None:
        return True
    # Small ground patches accommodate grid quantisation and the depth sampling pitch.
    dx = x-check_xy[0]
    strip = abs(y-check_xy[1]) < .40
    if np.count_nonzero((abs(dx) < .55) & strip) >= 2:
        return True
    # At 16 m one sampled image row spans about a metre of road. If the
    # former contact falls between rows require floor on BOTH sides of it.
    if check_xy[0] < 12.:
        return False
    pitch = min(1.2, 2.*(check_xy[0]-1.4)**2/(320.*1.525)+.12)
    return (np.count_nonzero(strip & (dx < 0) & (dx >= -pitch)) >= 2 and
            np.count_nonzero(strip & (dx > 0) & (dx <= pitch)) >= 2)


def rotation(yaw):
    return np.array([[cos(yaw), sin(yaw)], [-sin(yaw), cos(yaw)]])


def road_plane(x, y, z, max_x=6.):
    """Fit the near road, then remove outliers such as people or a kerb."""
    near = (x > 2.6) & (x < max_x) & (abs(y) < 1.4) & (abs(z) < .65)
    u, v, w = x[near][::4], y[near][::4], z[near][::4]
    if len(u) < 40 or np.ptp(u) < 1.0 or np.ptp(v) < .9:
        return None
    a = np.column_stack((u, v, np.ones_like(u)))
    fit = np.linalg.lstsq(a, w, rcond=None)[0]
    residual = w - a @ fit
    keep = abs(residual - np.median(residual)) < .055
    if keep.mean() < .6:
        return None
    fit = np.linalg.lstsq(a[keep], w[keep], rcond=None)[0]
    return fit if np.hypot(*fit[:2]) <= .25 and abs(fit[2]) <= .5 else None


def supported_plane(x, y, z):
    """Try adjacent road if an upright face or a mixed-height patch spoils the main fit."""
    fit = road_plane(x, y, z)
    if fit is not None:
        return fit
    fit = road_plane(x, y, z, max_x=4.75)
    if fit is not None:
        return fit
    # Keep the quality gates on an independent 4.75..8 m section, and
    # reject a high surface, unsupported extrapolation, or a change of grade.
    far = (x > 4.75) & (x < 8.) & (abs(y) < 1.4)
    fit = road_plane(x[far], y[far], z[far], max_x=8.)
    if fit is None:
        return None
    near = (x > 2.6) & (x <= 4.75) & (abs(y) < 1.4)
    err = z[near] - (fit[0]*x[near] + fit[1]*y[near] + fit[2])
    good = abs(err) < .055
    if (good.sum() < 160 or good.mean() < .30 or (err < -.10).mean() > .05
            or np.ptp(x[near][good]) < 1. or np.ptp(y[near][good]) < .9):
        return None
    return fit


def grade_floor(x, y, height):
    """Accept actual road samples on a gentle grade beyond the near plane.

    Fit a continuous profile through wide strips of ground. Never bridge a
    missing strip or a step. The occupied voxel tests still use the original
    heights and win over any ground sample in the same cell.
    """
    result = np.zeros(len(x), bool)
    ids = np.flatnonzero((x >= 6.) & (x < 19.) & (abs(y) < 1.85) & (abs(height) < .26))
    u, v, h = x[ids], y[ids], height[ids]
    previous_x, previous_z = 5.5, 0.
    for start in range(6, 19):
        strip = (u >= start) & (u < start+1)
        centre = strip & (abs(v) <= 1.25)
        if np.count_nonzero(centre) < 8:
            break
        current_x = np.median(u[centre])
        current_z = np.median(h[centre])
        if abs(current_z-previous_z) > .04*(current_x-previous_x)+.012:
            break
        close = strip & (abs(h-current_z) < .045)
        support = v[centre & close]
        if len(support) < 6 or np.ptp(support) < 1.05:
            break
        if start >= 8:
            result[ids[close]] = True
        previous_x, previous_z = current_x, current_z
    return result


def project(views, depths):
    """Align each exposure to the front exposure. Poses refer to the rear axle."""
    front = views["front"]
    ref = front["pose"]
    to_body = rotation(-ref[2])
    ground, objects, used = [], [], []
    plane = None
    for name in VIEWS:
        item = views.get(name)
        if (item is None or not item["valid"] or name not in depths or
                abs(int(item["stamp_ns"]) - int(front["stamp_ns"])) > MAX_SKEW_NS):
            continue
        camera = camera_model(name, item["k"])
        x, y, z = _camera_points(depths[name], camera)
        if not len(z):
            continue
        if name == "front":
            plane = supported_plane(x, y, z)
        if plane is None:
            return None
        if name == "front" and "cone_rgb" in item:
            item["cones"] = cone_returns(item.pop("cone_rgb"), depths[name], camera, plane)
        used.append(name)
        valid = (abs(x) > HALF_LENGTH + .10) | (abs(y) > HALF_WIDTH + .10)
        if name != "front":
            pose = item["pose"]
            theta = pose[2] - ref[2]
            dx, dy = (pose[:2] - ref[:2]) @ to_body
            x, y = (cos(theta)*(x+REAR_TO_CENTRE) - sin(theta)*y + dx - REAR_TO_CENTRE,
                    sin(theta)*(x+REAR_TO_CENTRE) + cos(theta)*y + dy)
        height = z - (plane[0]*x + plane[1]*y + plane[2])
        valid &= x*x + y*y < 19.8**2
        floor = valid & (abs(height) < .08)
        if name == "front":
            floor |= valid & grade_floor(x, y, height)
        ground.append(np.column_stack((x[floor], y[floor])))
        upright = valid & (height >= .30) & (height <= 2.35)
        objects.append(np.column_stack((x[upright], y[upright], height[upright])))
    if plane is None:
        return None
    return np.vstack(objects).astype("<f4", copy=False), np.vstack(ground), "+".join(used)


def path_hits(xy, cell, route, index, rear):
    """Compare occupied cell centres with successive full body rectangles."""
    future = route[index:index+int(LOOKAHEAD_M*10)+1:2]
    angle = future[:, 3] - rear[2]
    axis = np.column_stack((np.cos(angle), np.sin(angle)))
    centre = ((future[:, 1:3]-rear[:2]) @ rotation(-rear[2]) +
              REAR_TO_CENTRE * (axis-[1., 0.]))
    # Include cells touching the sides of the footprint at any heading.
    dx = xy[:, 0, None] - centre[:, 0]
    dy = xy[:, 1, None] - centre[:, 1]
    padding = .5 * cell * (abs(axis[:, 0]) + abs(axis[:, 1]))
    hit = ((abs(dx*axis[:, 0] + dy*axis[:, 1]) <= HALF_LENGTH + padding) &
           (abs(dy*axis[:, 0] - dx*axis[:, 1]) <= HALF_WIDTH + padding))
    indices = np.flatnonzero(hit.any(axis=0))
    distance = float(future[indices[0], 0]-future[0, 0]) if len(indices) else None
    return hit.any(axis=1), distance


def map_pose(reference, anchor, rear):
    """Use the same course alignment as course_rviz.estimate at exposure time."""
    theta = anchor[2] - reference[3]
    yaw = rear[2] + theta
    centre = (anchor[:2] + (rear[:2] - reference[1:3]) @ rotation(theta) +
              REAR_TO_CENTRE * np.array([cos(yaw), sin(yaw)]))
    return centre, yaw


def prepare(batch, poses, index, received):
    """Use the same paired messages without waiting for the curb classifier."""
    views, depths = {}, {}
    for name, (stamp, messages) in batch.items():
        if name not in poses:
            continue
        values = decode(name, messages)
        if values is None:
            continue
        rgb, depths[name], k, valid = values
        views[name] = dict(stamp_ns=stamp, k=k, valid=valid, pose=poses[name])
        if name == "front" and valid:
            camera = camera_model(name, k)
            views[name]["sedans"] = sedan_returns(rgb, depths[name], camera)
            if os.environ.get("WS5_CONES") == "1":
                views[name]["cone_rgb"] = rgb
            if os.environ.get("WS5_PEOPLE") == "1":
                views[name]["surface"] = {}
            views[name]["band"] = zebra(rgb, depths[name], camera, surface=views[name].get("surface"))
    if "front" in views:
        return views["front"], project(views, depths), index, received


class ObstacleMap:
    def __init__(self, node, trial, plan=PLAN):
        from nav_msgs.msg import OccupancyGrid
        from sensor_msgs.msg import PointCloud2, PointField
        from visualization_msgs.msg import MarkerArray
        self.node = node
        self.fields = [PointField(name=name, offset=4*i, datatype=PointField.FLOAT32,
                                  count=1) for i, name in enumerate("xyz")]
        self.cloud = node.create_publisher(PointCloud2, "/ws5_obstacles/points", 1)
        self.grid = node.create_publisher(OccupancyGrid, "/ws5_view/obstacle_map", 1)
        self.markers = node.create_publisher(MarkerArray, "/ws5_view/obstacles", 1)
        node.create_subscription(OccupancyGrid, "/ws5_obstacles/voxel_grid", self.receive, 1)
        self.pending = {}
        self.last = None
        self.last_stamp = -1
        self.latest = None
        self.tracker = CrossingTracker()
        self.walk = WalkGuard()
        self.people = os.environ.get("WS5_PEOPLE") == "1"
        self.warning = WarningOutput(node, trial) if self.people else None
        self.shoulder = ShoulderTracker()
        self.cones = ConeApproach()
        self.rejected = 0
        self.blocked_point = None
        self.free_count = 0
        self.count = 0
        self.worker = ThreadPoolExecutor(max_workers=1)
        self.job = None
        self.source = (trial / "obstacles.csv").open("x", buffering=1)
        self.log = csv.writer(self.source)
        self.log.writerow(["stamp_ns", "station_m", "views", "points", "ground_cells",
                           "occupied_cells", "path_cells", "first_hit_m", "age_ms",
                           "stop_gap_m", "to_stop_m", "contact_s_m", "road_visible",
                           "crossing_m", "lateral_m", "lateral_mps", "ttc_s", "crossing_control",
                           "crossing_remaining_s", "unconfirmed_motion", "exit_confirmed",
                           "sedans", "shoulder_gap_m", "shoulder_side_m", "parked_s_m",
                           "zebra", "zebra_near_m", "walk_start_m", "walk_cap_mps",
                           "person_hints", "yield_reason", "yield_gap_m", "tracks", "motion_reject", "gap_joined",
                           "sudden_entry", "cone_count", "cone_bumper_m"])
        self.route = np.load(plan / "drive.npy")
        course = np.loadtxt(plan / "course.csv", delimiter=",", skiprows=1)
        arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(course[:, :2], axis=0), axis=1))]
        self.anchors = np.column_stack([np.interp(self.route[:, 4], arc, v)
                                        for v in (*course[:, :2].T, np.unwrap(course[:, 2]))])
        node.create_timer(.02, self.poll)

    def submit(self, batch, poses, index, received):
        if self.job is None:
            self.job = self.worker.submit(prepare, batch, poses, index, received)

    def poll(self):
        self.expire()
        if self.job is not None and self.job.done():
            result = self.job.result()
            self.job = None
            if result is not None and time.monotonic() - result[3] < MAX_AGE:
                self.send(*result)

    def close(self):
        self.worker.shutdown(wait=True)
        self.source.close()
        if self.warning:
            self.warning.close()
        if self.job is not None:
            self.job.result()

    def send(self, front, observation, index, received):
        from sensor_msgs.msg import PointCloud2
        if observation is None:
            self.rejected += 1
            if self.rejected == 3 or self.rejected % 25 == 0:
                print("obstacle projection missing", self.rejected, "frames, front depth",
                      front.get("valid"), "at", index, flush=True)
            return
        self.rejected = 0
        xyz, floor, views = observation
        stamp = int(front["stamp_ns"])
        msg = PointCloud2(height=1, width=len(xyz), fields=self.fields,
                          point_step=12, row_step=len(xyz)*12, is_dense=True)
        msg.header.frame_id = "base_link"
        msg.header.stamp.sec, msg.header.stamp.nanosec = divmod(stamp, 10**9)
        msg.data.frombytes(xyz.tobytes())
        self.pending[stamp] = (received, index, front["pose"], floor, views, len(xyz),
                               front.get("sedans", ()), front.get("band"), front.get("surface"),
                               front.get("cones", ()))
        self.cloud.publish(msg)

    def expire(self):
        cutoff = time.monotonic() - MAX_AGE
        self.pending = {k: v for k, v in self.pending.items() if v[0] >= cutoff}
        if self.last is not None and self.last[0] < cutoff:
            _, grid = self.last
            self.last = None
            self.latest = None
            if self.warning:
                self.warning.write(self.warning.logic.clear(time.monotonic(), "expired"))
            self.free_count = 0
            grid.data = type(grid.data)("b", [-1]) * len(grid.data)
            self.grid.publish(grid)
            self.node.get_logger().warn("Depth costmap expired, cells reset to unknown")

    def receive(self, grid):
        stamp = grid.header.stamp.sec * 10**9 + grid.header.stamp.nanosec
        packet = self.pending.pop(stamp, None)
        if packet is None or stamp <= self.last_stamp or grid.header.frame_id != "base_link":
            return
        received, index, rear, floor, views, count, sedans, band, surface, row_points = packet
        age = time.monotonic() - received
        if age > MAX_AGE:
            return
        self.last_stamp = stamp
        info = grid.info
        cell = info.resolution
        origin = np.array([info.origin.position.x, info.origin.position.y])
        cells = np.frombuffer(grid.data, np.int8).reshape(info.height, info.width)
        row, col = np.nonzero(cells == 100)
        xy = origin + (np.column_stack((col, row)) + .5) * cell
        # Camera exposure can precede the control tick that delivered the batch.
        # Anchor the sweep to its pose, not the later position in the ROS executor.
        lo, hi = max(0, index-48), min(len(self.route), index+12)
        index = lo + int(np.argmin(np.sum((self.route[lo:hi, 1:3]-rear[:2])**2, axis=1)))
        hits, first = path_hits(xy, cell, self.route, index, rear)
        # Only ground actually sampled by depth can be free. Occupied wins.
        u, v = np.floor((floor - origin) / cell).astype(int).T
        inside = (u >= 0) & (u < info.width) & (v >= 0) & (v < info.height)
        cells[v[inside], u[inside]] = 0
        cells[row, col] = 100
        world = rear[:2] + REAR_TO_CENTRE * np.array([cos(rear[2]), sin(rear[2])])
        risk = self.tracker.detect(stamp * 1.e-9, cells, cell, origin, world,
                                   rotation(rear[2]), self.route, index, getattr(self.node, "speed", 0.))
        forecast = self.tracker.protect(stamp * 1.e-9, self.route[index, 0], risk, first)
        station = self.route[index, 0]
        cones = self.cones.update(stamp*1.e-9, row_points, world, rotation(rear[2]),
                                  self.route, index)
        cone_gap = min((s-station for s, _ in cones), default=None)
        if cone_gap is not None and not 0. <= cone_gap <= LOOKAHEAD_M:
            cone_gap = None
        self.walk.observe(stamp, station, band)
        hint_stamp, hints = person_observation(stamp, time.monotonic()) if self.people else (None, ())
        cars = world+np.asarray(sedans) @ rotation(rear[2]) if sedans else ()
        parked = self.shoulder.update(stamp*1.e-9, sedans, world, rotation(rear[2]),
                                      self.route, index)
        car = next((p for p in self.shoulder.candidates if p[0] == parked), None)
        cap, priority = self.walk.assess(station, self.tracker.tracks, hints, self.route, index, cars,
                                         speed=getattr(self.node, "speed", 0.), hint_stamp=hint_stamp,
                                         parked=car, cones=cones if self.cones.last == stamp*1.e-9 else ())
        # Allow for the difference between cluster centre and first body hit.
        yielding = priority is not None and (first is None or priority <= first + 1.)
        # A confirmed rapid entry goes through the existing crossing stop.
        # A nearer obstruction still takes priority over a different person.
        sudden = bool(yielding and self.walk.sudden and
                      (forecast is None or priority <= forecast + 1.))
        crossing = forecast is not None or sudden
        distance = min((d for d in (forecast, first, priority, cone_gap) if d is not None), default=None)
        gap = YIELD_GAP_M if yielding or crossing else STOP_GAP_M
        remaining = stop_target(distance, gap)
        free = False
        contact = None
        if crossing or yielding or (cone_gap is not None and distance == cone_gap):
            contact = float(self.route[index, 0]+distance)
            k = min(len(self.route)-1, index + round(distance*10))
            self.blocked_point = self.route[k, 1:3] + (REAR_TO_CENTRE+HALF_LENGTH)*np.array(
                [cos(self.route[k, 3]), sin(self.route[k, 3])])
            self.free_count = 0
        elif first is not None:
            contact = float(self.route[index, 0] + first)
            near = xy[hits]
            point = near[np.argmin(np.sum(near**2, axis=1))]
            self.blocked_point = world + point @ rotation(rear[2])
            self.free_count = 0
        else:
            check = None if self.blocked_point is None else (
                self.blocked_point-world) @ rotation(-rear[2])
            fy, fx = np.nonzero(cells == 0)
            ground = origin + (np.column_stack((fx, fy))+.5)*cell
            free = road_visible(ground, check)
            self.free_count = self.free_count+1 if free else 0
            if self.free_count >= CLEAR_FRAMES:
                self.blocked_point = None
        self.latest = Observation(stamp, received, contact, free, crossing, parked, cap, yielding or crossing)
        centre, yaw = map_pose(self.route[index], self.anchors[index], rear)
        grid.header.frame_id = "map"
        px, py = centre + origin @ rotation(yaw)
        info.origin.position.x, info.origin.position.y = float(px), float(py)
        info.origin.orientation.z, info.origin.orientation.w = sin(yaw/2), cos(yaw/2)
        self.grid.publish(grid)
        self.last = (received, grid)
        self.count += 1
        closest = min(self.shoulder.candidates, default=None)
        self.log.writerow([stamp, round(self.route[index, 4], 3), views, count,
                           np.count_nonzero(cells == 0), len(xy), int(hits.sum()),
                           "" if first is None else round(first, 2), round(age*1000, 1),
                           gap, "" if remaining is None else round(remaining, 2),
                           "" if contact is None else round(contact, 3), int(free),
                           *([round(float(a), 3) for a in risk] if risk else [""]*4), int(crossing),
                           round(self.tracker.until-stamp * 1.e-9, 3) if forecast is not None else "",
                           self.tracker.unconfirmed, int(self.tracker.exit_confirmed), len(sedans),
                           round(closest[0]-self.route[index, 0], 2) if closest else "",
                           round(closest[1], 2) if closest else "",
                           round(parked, 2) if parked is not None else "",
                           band[2] if band else "", band[0] if band else "",
                           round(self.walk.start, 2) if self.walk.start is not None else "",
                           round(cap, 3) if cap is not None else "", len(hints),
                           self.walk.reason if yielding else "forecast" if crossing else "",
                           round(priority, 2) if priority is not None else "",
                           len(self.tracker.tracks), self.tracker.rejected, int(self.tracker.joined), int(sudden),
                           len(cones), "" if cone_gap is None else round(cone_gap, 3)])
        if self.warning:
            self.warning.observe(stamp, station, self.walk, hint_stamp, surface, band,
                                 self.route, index, rear, yielding, sudden=sudden)
        if self.markers.get_subscription_count():
            self.draw(grid.header, centre + xy @ rotation(yaw), hits, cell, age, centre, remaining)

    def draw(self, header, xy, hits, cell, age, centre, remaining):
        from geometry_msgs.msg import Point
        from visualization_msgs.msg import Marker, MarkerArray
        shapes = MarkerArray()
        for idx, subset in enumerate((xy[~hits], xy[hits])):
            m = Marker(header=header, ns="obstacles", id=idx, type=Marker.CUBE_LIST)
            m.pose.orientation.w = 1.
            m.lifetime.nanosec = max(1, int((MAX_AGE-age)*1e9))
            m.scale.x = m.scale.y = float(cell)
            m.scale.z = .12
            m.color.r, m.color.g, m.color.b, m.color.a = (
                (1., .07, .20, 1.) if idx else (.81, .23, 1., 1.))
            m.points = [Point(x=float(x), y=float(y), z=.42) for x, y in subset]
            if not len(subset):
                m.action = Marker.DELETE
            shapes.markers.append(m)
        label = Marker(header=header, ns="obstacles", id=2, type=Marker.TEXT_VIEW_FACING)
        label.lifetime = m.lifetime
        label.pose.orientation.w = 1.
        label.pose.position = Point(x=float(centre[0]), y=float(centre[1]-8.), z=1.)
        label.text = f"NAV2   {len(xy)} cells   /   PATH   {int(hits.sum())}"
        if remaining is not None:
            gap = YIELD_GAP_M if self.latest.yielding else STOP_GAP_M
            label.text += f"\nTARGET {remaining:+.1f} m  (gap {gap:g} m)"
        if self.latest.walk_cap is not None:
            label.text += f"\nWALK {self.latest.walk_cap*3.6:g} km/h  {self.walk.reason}"
        if self.latest is not None and self.latest.crossing:
            label.text += "\nCROSSING"
        control = getattr(self.node, "obstacle_stop", None)
        if control is not None:
            label.text += f"\n{control.state}   clear {control.clear_count}/{CLEAR_FRAMES}"
        label.scale.z = .73
        label.color.r, label.color.g, label.color.b, label.color.a = (
            (1., .12, .1, 1.) if hits.any() else (.43, .08, .73, 1.))
        if self.warning:
            alert = self.warning.logic.record
            beacon(shapes, header, m.lifetime, centre, alert)
            if alert:
                label.text += f"\n{alert['state'].upper()}   {alert['context'].upper()}"
        shapes.markers.append(label)
        self.markers.publish(shapes)
