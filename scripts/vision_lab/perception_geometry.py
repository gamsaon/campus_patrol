"""Calibration and vector lane extraction for the experimental camera feed."""

from dataclasses import replace
from functools import lru_cache
from math import asin, atan, cos, degrees, isfinite, radians, sin, tan

import cv2
import numpy as np

from .contracts import CameraModel, Lane
from .curb_filter import CurbFilter


def estimate_vanishing_point_v(bgr: np.ndarray, camera: CameraModel) -> float | None:
    """Estimate vertical vanishing-point coordinate (full-res px) from road markings."""
    if bgr is None or bgr.ndim != 3:
        return None
    h, w = bgr.shape[:2]
    if h < 120 or w < 160:
        return None
    sx, sy = w / float(camera.width), h / float(camera.height)
    fy, cy = camera.fy * sy, camera.cy * sy
    y_top = max(0, int(cy - fy * tan(camera.pitch_rad) - 55.0 * sy))
    y_bot = max(y_top + 40, h - int(45.0 * sy))
    roi = bgr[y_top:y_bot]
    if roi.shape[0] < 40:
        return None
    # Half-resolution keeps Hough under ~0.6 ms while preserving sub-degree pitch accuracy.
    scale = 0.5
    small = cv2.resize(roi, (max(80, int(w * scale)), max(24, int(roi.shape[0] * scale))),
                       interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    yellow = cv2.inRange(hsv, (15, 70, 90), (40, 255, 255))
    white = cv2.inRange(hsv, (0, 0, 185), (180, 45, 255))
    edges = cv2.Canny(cv2.bitwise_or(yellow, white), 50, 150)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180.0, threshold=16, minLineLength=14, maxLineGap=8)
    if lines is None or len(lines) < 2:
        return None
    left_lines, right_lines = [], []
    inv = 1.0 / scale
    for x1, y1, x2, y2 in lines[:, 0]:
        dx, dy = float(x2 - x1), float(y2 - y1)
        if abs(dx) < 4.0 or abs(dy) < 4.0:
            continue
        slope = dy / dx
        if not (0.25 <= abs(slope) <= 3.5):
            continue
        x1f, x2f = x1 * inv, x2 * inv
        y1f, y2f = y1 * inv + y_top, y2 * inv + y_top
        length = float(np.hypot(x2f - x1f, y2f - y1f))
        entry = (length, slope, y1f - slope * x1f)
        (left_lines if slope < 0.0 else right_lines).append(entry)
    if not left_lines or not right_lines:
        return None
    left_lines.sort(reverse=True)
    right_lines.sort(reverse=True)
    v_votes = []
    v_lo, v_hi = cy - 100.0 * sy, cy + 80.0 * sy
    u_lo, u_hi = 0.15 * w, 0.85 * w
    for _, m1, b1 in left_lines[:12]:
        for _, m2, b2 in right_lines[:12]:
            if abs(m1 - m2) < 0.35:
                continue
            u_int = (b2 - b1) / (m1 - m2)
            v_int = m1 * u_int + b1
            if u_lo <= u_int <= u_hi and v_lo <= v_int <= v_hi:
                v_votes.append(v_int)
    if len(v_votes) < 20 or float(np.std(v_votes)) > 6.5 * sy:
        return None
    return float(np.median(v_votes)) / sy


class PitchCompensator:
    """Fuse IMU pitch changes and RGB vanishing-point shifts into a bounded front camera pitch delta."""

    def __init__(self, *, max_up_rad=0.020, max_down_rad=0.015, imu_tau_s=0.45,
                 smooth_alpha=0.18, max_step_rad=0.003, min_active_grade=0.035,
                 max_turn_steering_rad=0.12):
        self.max_up_rad = float(max_up_rad)
        self.max_down_rad = float(max_down_rad)
        self.imu_tau_s = float(imu_tau_s)
        self.smooth_alpha = float(smooth_alpha)
        self.max_step_rad = float(max_step_rad)
        self.min_active_grade = float(min_active_grade)
        self.max_turn_steering_rad = float(max_turn_steering_rad)
        self.reset()

    def reset(self):
        self.last_stamp = None
        self.ema_grade_rad = 0.0
        self.vp_flat_pitch_rad = None
        self.delta_rad = 0.0
        self.last_vp_v = None
        self.last_delta_imu = 0.0
        self.last_delta_vp = 0.0

    def adjust(self, bgr: np.ndarray, camera: CameraModel, stamp: float,
               imu_grade: float, steering_rad: float = 0.0, *, in_junction: bool = False) -> CameraModel:
        grade_clamped = max(-0.5, min(0.5, float(imu_grade))) if isfinite(imu_grade) else 0.0
        grade_rad = asin(grade_clamped)
        turning = in_junction or abs(float(steering_rad)) >= self.max_turn_steering_rad
        if turning or self.last_stamp is None or stamp <= self.last_stamp or stamp - self.last_stamp > 2.0:
            # During a turn on a sloped road, IMU pitch rotates with yaw even when
            # the car sits flat on the road; reset the EMA so turn exit starts clean.
            self.ema_grade_rad = grade_rad
        else:
            dt = stamp - self.last_stamp
            alpha = min(1.0, dt / max(self.imu_tau_s, 0.15))
            self.ema_grade_rad += alpha * (grade_rad - self.ema_grade_rad)
        self.last_stamp = stamp

        # High-frequency IMU pitch change (braking nose-dive, abrupt valley/crest transitions).
        # Nose dipping down (grade_rad < ema) means the road ahead tilts UP -> larger effective pitch.
        delta_imu = 0.0 if turning else -(grade_rad - self.ema_grade_rad)
        on_slope = (not turning) and (abs(grade_clamped) >= self.min_active_grade or abs(delta_imu) >= 0.022)

        delta_vp = 0.0
        v_vp = None
        if on_slope or (self.vp_flat_pitch_rad is None and not turning and abs(grade_clamped) < 0.015 and abs(steering_rad) < 0.05):
            v_vp = estimate_vanishing_point_v(bgr, camera)
        self.last_vp_v = v_vp
        if v_vp is not None:
            vp_pitch = atan((camera.cy - v_vp) / camera.fy)
            if self.vp_flat_pitch_rad is None:
                if not turning and abs(grade_clamped) < 0.015 and abs(steering_rad) < 0.05:
                    self.vp_flat_pitch_rad = vp_pitch
            elif on_slope:
                delta_vp = max(-0.020, min(0.020, vp_pitch - self.vp_flat_pitch_rad))

        self.last_delta_imu = delta_imu
        self.last_delta_vp = delta_vp
        if not on_slope:
            raw_delta = 0.0
        else:
            raw_delta = 0.55 * delta_vp + 0.45 * delta_imu
            raw_delta = max(-self.max_down_rad, min(self.max_up_rad, raw_delta))

        target = (1.0 - self.smooth_alpha) * self.delta_rad + self.smooth_alpha * raw_delta
        step = max(-self.max_step_rad, min(self.max_step_rad, target - self.delta_rad))
        self.delta_rad += step
        if abs(self.delta_rad) < 1.e-4:
            return camera
        effective = max(0.055, min(0.110, camera.pitch_rad + self.delta_rad))
        return replace(camera, pitch_rad=effective)

    @property
    def delta_deg(self) -> float:
        return degrees(self.delta_rad)


def compensate_side_camera(bgr: np.ndarray, camera: CameraModel, side: str,
                           imu_grade: float = 0.0) -> CameraModel:
    """Adjust side-camera pitch and roll when open sky dips below the flat horizon on a downhill exit."""
    h, w = bgr.shape[:2]
    if h < 40 or w < 40 or side not in ("left", "right"):
        return camera
    v_nom = camera.cy - camera.fy * tan(camera.pitch_rad)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    sky = ((hsv[:, :, 0] >= 95) & (hsv[:, :, 0] <= 125)
           & (hsv[:, :, 1] >= 40) & (hsv[:, :, 2] >= 120))
    limit = int(h * 0.72)
    pts = []
    for u in range(16, w - 16, 8):
        col = sky[:limit, u]
        if col[:8].all():
            pts.append(int(np.flatnonzero(col)[-1]))
    if len(pts) < 8:
        return camera
    v_hor = float(np.percentile(pts, 85))
    if v_hor <= v_nom + 3.0:
        return camera
    eff_pitch = atan((camera.cy - v_hor) / camera.fy) + radians(1.0)
    eff_pitch = max(radians(1.8), min(camera.pitch_rad, eff_pitch))
    grade_clamped = max(-0.5, min(0.5, float(imu_grade))) if isfinite(imu_grade) else 0.0
    theta = asin(grade_clamped)
    # Left camera looks along +Y_ego so +X_ego (uphill ahead) sits on the right side
    # of the image (optical_left < 0); a level exit slopes down to the right, which
    # requires negative roll_rad in project_ground() to level optical_up.
    eff_roll = max(-0.12, min(0.12, -theta if side == "left" else theta))
    # Quantize slightly to keep side_ground_maps LRU cache hits high.
    eff_pitch = round(eff_pitch / 0.004) * 0.004
    eff_roll = round(eff_roll / 0.004) * 0.004
    if abs(eff_pitch - camera.pitch_rad) < 1e-4 and abs(eff_roll - camera.roll_rad) < 1e-4:
        return camera
    return replace(camera, pitch_rad=eff_pitch, roll_rad=eff_roll)


def project_ground(camera: CameraModel, u: float, v: float,
                   max_distance: float = 55.0) -> tuple[float, float] | None:
    """Intersect a pixel ray with the local flat road, in x-forward, y-left."""
    c, s = cos(camera.pitch_rad), sin(camera.pitch_rad)
    optical_left = (camera.cx - u) / camera.fx
    optical_up = (camera.cy - v) / camera.fy
    if camera.roll_rad:
        cr, sr = cos(camera.roll_rad), sin(camera.roll_rad)
        optical_left, optical_up = (cr * optical_left - sr * optical_up,
                                    sr * optical_left + cr * optical_up)
    down = s - c * optical_up
    if down <= 1e-4:
        return None
    scale = camera.height_m / down
    forward = scale * (c + s * optical_up)
    if not 0. < forward <= max_distance-camera.camera_x_m:
        return None
    left = scale * optical_left
    a, b = cos(camera.yaw_rad), sin(camera.yaw_rad)
    return camera.camera_x_m+a*forward-b*left, camera.camera_y_m+b*forward+a*left


def ground_to_image(camera: CameraModel, xs, ys, *, ground_z=0.):
    """Project ground-plane coordinates back into the unscaled frame."""
    c, s = cos(camera.pitch_rad), sin(camera.pitch_rad)
    dx = np.asarray(xs) - camera.camera_x_m
    dy = np.asarray(ys) - camera.camera_y_m
    a, b = cos(camera.yaw_rad), sin(camera.yaw_rad)
    front = a * dx + b * dy
    left = -b * dx + a * dy
    height = camera.height_m - ground_z
    forward = c * front + s * height
    up = s * front - c * height
    if camera.roll_rad:
        cr, sr = cos(camera.roll_rad), sin(camera.roll_rad)
        left, up = cr * left + sr * up, -sr * left + cr * up
    with np.errstate(divide="ignore", invalid="ignore"):
        u = camera.cx - camera.fx * left / forward
        v = camera.cy - camera.fy * up / forward
    return u, v


@lru_cache(maxsize=32)
def side_ground_maps(camera, x0, y0, rows, cols):
    """Remap a lateral camera into the shared 20 × 8 cm vehicle grid."""
    x = x0 + np.arange(rows)[:, None] * .2
    y = y0 - np.arange(cols)[None, :] * .08
    ahead = (x-camera.camera_x_m)*cos(camera.yaw_rad) + (y-camera.camera_y_m)*sin(camera.yaw_rad)
    u, v = ground_to_image(camera, x, y)
    visible = ((ahead > 0.) & (u >= 1.) & (u < camera.width-1.) &
               (v >= 1.) & (v < camera.height-1.))
    return tuple(np.where(visible, m, -1.).astype(np.float32) for m in (u, v)), visible


@lru_cache(maxsize=4)
def _near_patch(camera):
    # Examine the visible ground immediately ahead of the front bumper.
    forward = np.array([3.6, 3.6, 4.4, 4.4])
    left = np.array([-0.55, 0.55, 0.55, -0.55])
    pixels = np.rint(np.column_stack(ground_to_image(camera, forward, left))).astype(np.int32)
    if np.any(pixels < 0) or np.any(pixels >= (camera.width, camera.height)):
        return None
    x, y, w, h = cv2.boundingRect(pixels)
    mask = np.zeros((h, w), np.uint8)
    cv2.fillConvexPoly(mask, pixels - (x, y), 1)
    return slice(y, y+h), slice(x, x+w), mask.astype(bool)


def front_grass_fraction(image, camera):
    """Fraction of the near patch with AvSim's green grass appearance."""
    patch = _near_patch(camera)
    if patch is None:
        return None
    ys, xs, mask = patch
    hsv = cv2.cvtColor(image[ys, xs], cv2.COLOR_BGR2HSV)
    green = cv2.inRange(hsv, (38, 35, 35), (88, 255, 255))
    return float(np.mean(green[mask] > 0))


class GrassWatch:
    """Confirm persistent grass across distinct camera exposures."""
    def __init__(self):
        self.start = self.last = None
        self.frames = 0

    def update(self, stamp, fraction):
        if stamp is None or stamp == self.last:
            return False
        if self.last is not None and not 0 < stamp - self.last <= 0.7:
            self.start, self.frames = None, 0
        self.last = stamp
        if fraction is None or not 0.65 <= fraction <= 1:
            self.start, self.frames = None, 0
            return False
        if self.start is None:
            self.start = stamp
        self.frames += 1
        return self.frames >= 3 and stamp - self.start >= 0.4


@lru_cache(maxsize=4)
def _crosswalk_grid(camera):
    forward = np.arange(3.0, 22.1, 0.25, dtype=np.float32)
    left = np.arange(-1.8, 1.81, 0.05, dtype=np.float32)
    x, y = np.meshgrid(forward, left, indexing="ij")
    u, v = ground_to_image(camera, x, y)
    return forward, u.astype(np.float32), v.astype(np.float32)


def crosswalk_band(image, camera):
    """Observed forward interval of repeated zebra stripes across the current approach."""
    forward, u, v = _crosswalk_grid(camera)
    ground = cv2.remap(image, u, v, cv2.INTER_LINEAR)
    hsv = cv2.cvtColor(ground, cv2.COLOR_BGR2HSV)
    white = (hsv[:, :, 1] < 65) & (hsv[:, :, 2] > 175)
    # On a crosswalk, multiple short white bands separated by asphalt
    # recur across consecutive forward rows. An unbroken stop line has one band.
    rows = np.zeros(len(forward), bool)
    for i in np.flatnonzero(white.sum(axis=1) >= 8):
        line = white[i]
        edges = np.flatnonzero(np.diff(np.r_[False, line, False]))
        begin, end = edges[::2], edges[1::2]
        widths = (end - begin) * 0.05
        centers = (end + begin)[(widths >= 0.18) & (widths <= 0.90)] * 0.025
        spacings = np.diff(centers)
        rows[i] = np.any((spacings >= 0.55) & (spacings <= 1.35))
    edges = np.flatnonzero(np.diff(np.r_[False, rows, False]))
    for begin, end in zip(edges[::2], edges[1::2]):
        if end - begin >= 5:
            return float(forward[begin]), float(forward[end-1])
    return None


def crosswalk_distance(image, camera):
    band = crosswalk_band(image, camera)
    return band[0] if band else None


def _runs(mask, coordinates):
    starts = np.flatnonzero(np.diff(np.r_[False, mask, False]) == 1)
    return [
        float((coordinates[lo] + coordinates[hi - 1]) * 0.5)
        for lo, hi in zip(starts[::2], starts[1::2])
        if hi - lo <= 11
    ]


def surface_masks(road):
    if getattr(road, "depth_only_curbs", False):
        return road.pavement
    return _rgb_surface(road.ground_hsv, road.markings[0])


def outlet_asphalt(bgr, hsv):
    blue, red = bgr[..., 0].astype(np.int16), bgr[..., 2].astype(np.int16)
    saturation, value = hsv[..., 1], hsv[..., 2]
    return (blue >= red + 2) & (saturation < 100) & (value > 27) & (value < 167)


def _rgb_surface(hsv, yellow):
    hue, sat, value = cv2.split(hsv)
    blue, _, red = cv2.split(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR))
    asphalt = (blue.astype(np.int16) >= red.astype(np.int16)+2) & (sat < 100) & (value < 159)
    red_road = ((hue < 12) | (hue > 171)) & (sat > 85)
    pavement = (asphalt | red_road).astype(np.uint8)
    # Across a zebra crossing, painted bars split the same road into pieces.
    # Fill bright gaps only where pavement is present on both sides of the bar.
    across = cv2.morphologyEx(pavement, cv2.MORPH_CLOSE, np.ones((1,19), np.uint8))
    along = cv2.morphologyEx(pavement, cv2.MORPH_CLOSE, np.ones((7,1), np.uint8))
    paint = ((sat < 84) & (value > 98)) | yellow
    pavement |= (across | along) & paint
    connected = cv2.morphologyEx(pavement, cv2.MORPH_CLOSE, np.ones((3, 7), np.uint8))
    return connected.astype(bool)


_PROPOSAL_Y = np.arange(13.0, -13.01, -.10, dtype=np.float32)


@lru_cache(maxsize=12)
def _rgb_curb_maps(camera, plane, far_m):
    xs = np.arange(-1.8, far_m + .01, .2, dtype=np.float32)
    x, y = xs[:, None], _PROPOSAL_Y[None, :]
    a, b, c = plane
    u, v = ground_to_image(camera, x, y, ground_z=a*x + b*y + c)
    ahead = (x-camera.camera_x_m)*cos(camera.yaw_rad) + (y-camera.camera_y_m)*sin(camera.yaw_rad)
    seen = ((ahead > 0.) & (u >= 1.) & (u < camera.width-1.)
            & (v >= 1.) & (v < camera.height-1.))
    maps = tuple(np.where(seen, coordinate, -1.).astype(np.float32) for coordinate in (u, v))
    return xs, maps, seen


def suggest_rgb_curbs(bgr: np.ndarray, camera: CameraModel, *, ground_plane=None, far_m=17.) -> np.ndarray:
    """Propose metric curb locations in this camera's current RGB frame."""
    if bgr.shape != (camera.height, camera.width, 3) or bgr.dtype != np.uint8:
        return np.empty((0, 2), np.float32)
    # Quantize the optional ground fit for map reuse and suppress tiny
    # frame-to-frame variations in the RGB search coordinates.
    if ground_plane is None:
        plane = (0., 0., 0.)
    else:
        plane = tuple(round(float(value), 2) for value in ground_plane)
    xs, maps, seen = _rgb_curb_maps(camera, plane, far_m)
    hsv = cv2.remap(cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV), *maps, cv2.INTER_NEAREST)
    yellow = cv2.inRange(hsv, (15, 65, 80), (43, 255, 255)).astype(bool)
    pavement = _rgb_surface(hsv, yellow) & seen
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 22, 60)
    edges = cv2.remap(cv2.dilate(edges, np.ones((3, 3), np.uint8)), *maps, cv2.INTER_NEAREST)
    curbs = CurbFilter(xs, _PROPOSAL_Y, None, minimum_gap=0., bend_allowance=0.)
    curbs.update(pavement, seen, hsv, edges, defer_distance=True)
    i, j = np.nonzero(curbs.contact)
    return np.column_stack((xs[i], _PROPOSAL_Y[j]))


class RoadGeometry:
    def __init__(self, lane_width, stop_fraction, white_min_value=148, adaptive_markings=False, vehicle=None,
                 *, side_cameras=False, depth_only_curbs=False, rgb_primary_range_m=None):
        if not 0 < white_min_value <= 255:
            raise ValueError("Road white minimum value must be between 1 and 255")
        if depth_only_curbs and vehicle is None:
            raise ValueError("Depth curb planning requires vehicle geometry")
        self.lane_width = lane_width
        self.stop_fraction = stop_fraction
        self.white_min_value = white_min_value
        self.adaptive_markings = adaptive_markings
        self.depth_only_curbs = depth_only_curbs
        self.vehicle = vehicle
        self.pavement = self.curb = None
        self.single_offset = float(vehicle.boundary_offset()) if vehicle else lane_width/2
        self.minimum_width = float(2*vehicle.boundary_offset(minimum=True)) if vehicle else 0.
        self.markings = None
        self.transverse_white = None
        self.yellow_lane_mask = None
        self.xs = np.arange(2.6, 36.01, 0.2, dtype=np.float32)
        self.forward_start = 0
        self.side_cameras = side_cameras
        if side_cameras:
            beside = np.arange(-11, 13, dtype=np.float32) * .2
            self.forward_start = len(beside)
            self.xs = np.r_[beside, self.xs]
        half_width = 18.02 if adaptive_markings else 8.5
        self.ys = np.arange(half_width, -half_width-0.01, -0.08, dtype=np.float32)
        self.grid_x, self.grid_y = np.meshgrid(self.xs, self.ys, indexing="ij")
        self.rgb_map = self.rgb_map_range = None
        if rgb_primary_range_m is not None:
            if not depth_only_curbs or not 0. < rgb_primary_range_m <= self.xs[-1]:
                raise ValueError("A primary RGB map needs a Depth profile and a range inside the camera grid")
            self.rgb_map_range = self.grid_x**2 + self.grid_y**2 <= rgb_primary_range_m**2
        self.curb_filter = CurbFilter(self.xs,self.ys,vehicle) if vehicle else None
        self._map_key = None

    def sample_ground(self, mask, xy, *, unknown=None):
        rows = np.rint((xy[...,0]-self.xs[0])/.2).astype(int)
        cols = np.rint((self.ys[0]-xy[...,1])/.08).astype(int)
        valid = (rows >= 0) & (rows < mask.shape[0]) & (cols >= 0) & (cols < mask.shape[1])
        values = mask[rows.clip(0,mask.shape[0]-1),cols.clip(0,mask.shape[1]-1)]
        return valid & values if unknown is None else np.where(valid, values, unknown)

    def _image_edges(self, hsv, native_image):
        gray = hsv[..., 2] if native_image is None else cv2.cvtColor(native_image, cv2.COLOR_BGR2GRAY)
        maps = self._maps if native_image is None else self.native_maps
        kernel = np.ones((3, 3), np.uint8)
        edges = cv2.dilate(cv2.Canny(gray, 22, 60), kernel)
        metric = cv2.remap(edges, *maps, cv2.INTER_NEAREST)
        if self.side_cameras:
            metric[~self._front_seen] = 0
            for image, maps, added in self.side_remaps:
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                edges = cv2.dilate(cv2.Canny(gray, 22, 60), kernel)
                metric[added] = cv2.remap(edges, *maps, cv2.INTER_NEAREST)[added]
        return metric

    def _primary_camera_map(self, yellow, edges):
        """Build the RGB layer before any Depth classification mutates the road masks."""
        visible = self.seen & self.rgb_map_range
        pavement = _rgb_surface(self.ground_hsv, yellow) & visible & (self.ground_hsv[..., 2] > 27)
        curb = CurbFilter(self.xs, self.ys, self.vehicle)
        curb.update(pavement, visible, self.ground_hsv, edges, defer_distance=True)
        road = curb.junction_pavement & ~curb.obstacle
        labels = np.full(visible.shape, -1, np.int8)
        labels[road] = 0
        labels[road & yellow] = 99
        labels[curb.obstacle] = 100
        return labels

    def yellow_lane_points(self):
        """Metric samples of visible yellow paint supported by pavement."""
        if self.yellow_lane_mask is None:
            return np.empty((0, 2))
        return self.visible_ground_points(self.yellow_lane_mask)

    def visible_ground_points(self, mask):
        rows, cols = np.nonzero(mask & self.seen)
        return np.column_stack((self.xs[rows], self.ys[cols]))

    def curbed_paint_side(self, points, normals):
        """Sign along each normal towards a directly visible curb beside this stripe."""
        result = np.zeros(len(points), np.int8)
        near = (points[:, 0] >= 3.3) & (points[:, 0] <= 11.)
        if self.curb is None or not near.any():
            return result
        xy, normal = points[near], normals[near]
        tangent = np.column_stack((normal[:, 1], -normal[:, 0]))
        stations = xy[:, None] + tangent[:, None]*np.array([-.24, 0., .24])[None, :, None]
        distances = np.arange(.06, 1.21, .06)
        offset = np.array([-1., 1.])[:, None] * distances
        probes = stations[:, :, None, None] + normal[:, None, None, None]*offset[None, None, :, :, None]
        seen = self.sample_ground(self.seen, probes)
        curb = self.sample_ground(self.curb, probes[..., :14, :]).any(axis=-1)
        far = probes[..., 11:, :]
        paved = self.sample_ground(self.curb_filter.junction_pavement, far)
        visible = seen[..., 11:].all(axis=-1)
        sidewalk = visible & (paved.mean(axis=-1) <= .2) & curb
        asphalt = visible & (paved.mean(axis=-1) >= .8)
        # Each observation needs the paint itself, a curb foot and visible
        # non-pavement behind it, plus pavement on the opposite side.
        stripe_probes = stations[:, :, None] + normal[:, None, None]*np.array([-.1, 0., .1])[None, None, :, None]
        paint = self.sample_ground(self.white_lane_mask, stripe_probes).any(axis=-1)
        support = (sidewalk & asphalt[..., ::-1] & paint[..., None]).sum(axis=1) >= 2
        result[near] = support[:, 1].astype(np.int8)-support[:, 0].astype(np.int8)
        return result

    def _metric_masks(self, hsv, camera, side_views=()):
        height, width = hsv.shape[:2]
        key = camera, height, width
        if key != self._map_key:
            u, v = ground_to_image(camera, self.grid_x, self.grid_y)
            self.native_maps = np.asarray(u,np.float32),np.asarray(v,np.float32)
            front_limit = camera.height * .97 if self.side_cameras else camera.height-1
            self._front_seen = ((self.grid_x > camera.camera_x_m) & (u >= 1) & (u < camera.width-1) &
                                (v >= 1) & (v < front_limit))
            self._maps = (
                np.asarray(u * (width / camera.width), dtype=np.float32),
                np.asarray(v * (height / camera.height), dtype=np.float32),
            )
            self._map_key = key
        metric = cv2.remap(hsv, *self._maps, cv2.INTER_NEAREST)
        self.seen = self._front_seen.copy() if self.side_cameras else self._front_seen
        self.side_remaps = []
        self.side_cells = {}
        if self.side_cameras:
            metric[~self.seen] = 0
        for name, native, model in side_views:
            maps, visible = side_ground_maps(model, float(self.xs[0]), float(self.ys[0]),
                                            len(self.xs), len(self.ys))
            added = visible & ~self.seen
            lateral_hsv = cv2.cvtColor(native, cv2.COLOR_BGR2HSV)
            metric[added] = cv2.remap(lateral_hsv, *maps, cv2.INTER_NEAREST)[added]
            self.seen |= added
            self.side_remaps.append((native, maps, added))
            self.side_cells[name] = int(added.sum())
        hue, saturation, value = np.moveaxis(metric, 2, 0)
        yellow = (hue >= 15) & (hue <= 43) & (saturation >= 105) & (value >= 100)
        if self.adaptive_markings:
            # Backlight dilutes chroma. A hue and absolute color difference
            # reject bright neutral reflections.
            chroma = saturation.astype(np.float32) * value / 255.0
            yellow = (hue >= 16) & (hue <= 39) & (saturation >= 27) & (chroma >= 17) & (value >= 68)
        if self.depth_only_curbs:
            empty = np.zeros_like(yellow)
            self.markings = (yellow, empty)
            self.ground_hsv = metric
            self.transverse_white = None
            return yellow, empty, empty
        white = (saturation <= 76) & (value >= self.white_min_value)
        red = ((hue < 13) | (hue > 170)) & (saturation > 90)
        asphalt = ((saturation <= 88) | red) & (value > 28) & (value < 149)
        if not self.adaptive_markings:
            return yellow, white, asphalt

        # A longitudinal stripe has darker road on both sides at the same range.
        # At 8 cm per column these samples span 0.24–0.40 m on either side.
        level = value.astype(np.float32)
        flank = cv2.blur(level, (3, 1))
        padded = np.pad(flank, ((0, 0), (4, 4)), mode="edge")
        background = np.maximum(padded[:, :-8], padded[:, 8:])
        stripe = (level - background) >= np.maximum(17.0, 0.48 * background)
        white_stripe = (saturation <= 82) & (value >= 70) & stripe
        self.markings = (yellow, white_stripe)
        self.ground_hsv = metric
        # Broad transverse stripes have different geometry. Keep their own mask.
        self.transverse_white = white
        return yellow, white_stripe, asphalt

    def front_tracking_masks(self, image, camera):
        """Project observed front-road corners separately for the left and right boundary."""
        yellow, white, asphalt = self._metric_masks(cv2.cvtColor(image, cv2.COLOR_BGR2HSV), camera)
        pavement = (surface_masks(self) if self.adaptive_markings else asphalt) & self.seen
        pale_paint = self.transverse_white if self.adaptive_markings else white
        near_pavement = cv2.dilate(pavement.astype(np.uint8), np.ones((3, 5), np.uint8)).astype(bool)
        paint = (yellow | white | pale_paint) & near_pavement & self.seen
        candidates = np.zeros_like(self.seen)
        span = 4  # Compare the boundary 0.8 m ahead and behind each cell.
        long_kernel = np.ones((7, 1), np.uint8)
        side_kernel = np.ones((1, 7), np.uint8)
        for layer in (pavement, paint):
            values = cv2.morphologyEx(layer.astype(np.uint8), cv2.MORPH_CLOSE, long_kernel)
            nearby = cv2.dilate(values, side_kernel).astype(bool)
            present = values.astype(bool)
            before, after = np.roll(present, span, axis=0), np.roll(present, -span, axis=0)
            changed = (before & ~np.roll(nearby, -span, axis=0)) | (after & ~np.roll(nearby, span, axis=0))
            longitudinal = np.abs(cv2.Sobel(values, cv2.CV_16S, 0, 1, ksize=3))
            lateral = np.abs(cv2.Sobel(values, cv2.CV_16S, 1, 0, ksize=3))
            # Verify that the change persists over a metric baseline as well as
            # at the pixel edge. Sampling a long stripe can make small steps.
            candidates |= changed & (longitudinal >= 2) & (longitudinal >= lateral)
        interior = cv2.erode(self.seen.astype(np.uint8), np.ones((2*span+1, 3), np.uint8)).astype(bool)
        interior[:span] = interior[-span:] = False
        candidates &= interior & (self.grid_x <= camera.camera_x_m+17.) & (abs(self.grid_y) <= 8.)
        masks = []
        for direction in (1., -1.):
            side = candidates & (direction*self.grid_y >= .5)
            u, v = (np.rint(axis[side]).astype(int) for axis in self.native_maps)
            mask = np.zeros(image.shape[:2], np.uint8)
            mask[v, u] = 1
            masks.append(cv2.dilate(mask, np.ones((7, 7), np.uint8)))
        return tuple(masks)

    def _choose_boundaries(self, yellow, white, last_center):
        lefts = [y for y in yellow if abs(y - last_center) <= 4.0]
        pair = []
        for left in lefts:
            for right in white:
                gap = left - right
                if 0.65 * self.lane_width <= gap <= 1.55 * self.lane_width:
                    center = (left + right) * 0.5
                    score = abs(gap - self.lane_width) + 1.1 * abs(center - last_center)
                    pair.append((score, left, right))
        if pair:
            _, left, right = min(pair)
            return left, right, 1.0
        expected_left = last_center + self.lane_width * 0.5
        expected_right = last_center - self.lane_width * 0.5
        # Some sections have white markings on both sides of the right lane.
        for left in white:
            if abs(left - expected_left) > 1.25:
                continue
            for right in white:
                gap = left - right
                if abs(right - expected_right) <= 1.25 and 0.7 * self.lane_width <= gap <= 1.4 * self.lane_width:
                    score = abs(gap - self.lane_width) + abs((left + right) * 0.5 - last_center)
                    pair.append((score, left, right))
        if pair:
            _, left, right = min(pair)
            return left, right, 0.80
        right = min(white, key=lambda y: abs(y - expected_right), default=None)
        left = min(lefts, key=lambda y: abs(y - expected_left), default=None)
        if right is not None and abs(right - expected_right) <= 1.5:
            return right + self.lane_width, right, 0.54
        if left is not None and abs(left - expected_left) <= 1.5:
            return left, left - self.lane_width, 0.48
        return None

    def _curb_edges(self, image_edges, *, defer_distance=False):
        self.pavement = surface_masks(self)
        if self.side_cameras:
            self.pavement &= self.seen
        edges = self.curb_filter.update(self.pavement, self.seen, self.ground_hsv, image_edges,
                                        defer_distance=defer_distance)
        self.curb = self.curb_filter.contact
        return edges

    def _depth_cells(self, points):
        """Rasterize metric ground coordinates from calibrated depth observations."""
        mask = np.zeros_like(self.seen)
        curb = self.curb_filter
        points = np.asarray(points, dtype=float).reshape(-1, 2)
        points = points[np.isfinite(points).all(axis=1)]
        rows = np.rint((points[:, 0] - curb.x0) / curb.dx)
        cols = np.rint((curb.y0 - points[:, 1]) / curb.dy)
        h, w = mask.shape
        inside = (rows >= 0) & (rows < h) & (cols >= 0) & (cols < w)
        mask[rows[inside].astype(int), cols[inside].astype(int)] = True
        return mask, points[inside]

    def _merge_depth_curbs(self, curb_edges, observations):
        contacts = np.zeros_like(self.seen)
        raised = np.zeros_like(self.seen)
        ground = np.zeros_like(self.seen)
        measured_sides = [np.zeros_like(self.seen), np.zeros_like(self.seen)]
        obstacles = []
        # A step close to the lateral direction supports a lane rail. A curb
        # across the route remains a physical obstruction without a lane side.
        probe = np.ones((3, 6), np.uint8)
        probe[:, 0] = 0
        for observation in observations:
            if self.depth_only_curbs and observation.ground is not None:
                observed_surface, _ = self._depth_cells(observation.ground)
                ground |= observed_surface
                support = getattr(observation, "outlet_support", None)
                if support is not None:
                    ground |= self._depth_cells(support)[0]
            measured_contact, contact_xy = self._depth_cells(observation.contacts)
            if not measured_contact.any():
                continue
            measured_raised, raised_xy = self._depth_cells(observation.raised)
            obstacles.extend((contact_xy, raised_xy))
            contacts |= measured_contact
            raised |= measured_raised
            upper = measured_raised.astype(np.uint8)
            left = cv2.dilate(upper, probe[:, ::-1], anchor=(5, 1)).astype(bool)
            right = cv2.dilate(upper, probe, anchor=(0, 1)).astype(bool)
            measured_sides[0] |= measured_contact & left & ~right
            measured_sides[1] |= measured_contact & right & ~left
        self.depth_curb_cells = int(contacts.sum())
        self.depth_raised_cells = int(raised.sum())
        self.depth_contact_mask = contacts
        curb = self.curb_filter
        if self.depth_only_curbs:
            # Only bridge one-cell sampling holes between observed ground
            # returns. Unknown regions and raised surfaces stay non-drivable.
            filled = cv2.morphologyEx(ground.astype(np.uint8), cv2.MORPH_CLOSE,
                                      np.ones((3, 3), np.uint8),
                                      borderType=cv2.BORDER_CONSTANT, borderValue=0)
            self.seen = curb.seen = ground | filled.astype(bool)
            self.pavement = curb.pavement = curb.junction_pavement = self.seen.copy()
            self.curb = curb.contact = np.zeros_like(contacts)
            curb.obstacle = np.zeros_like(contacts)
            curb.distance = None
        if not self.depth_curb_cells:
            return curb_edges
        self.depth_obstacle_points = np.concatenate(obstacles)
        blocked = contacts | raised
        self.seen = curb.seen = self.seen | blocked
        self.curb = curb.contact = self.curb | contacts
        self.pavement = curb.pavement = self.pavement & ~blocked
        curb.junction_pavement = curb.junction_pavement & ~blocked
        curb.obstacle = curb.obstacle | blocked
        # Tolerate a one-row gap between a rail sample and the observed contact.
        # The obstacle layer still contains only the measured cells.
        return tuple(edge | cv2.dilate(side.astype(np.uint8), np.ones((3, 1), np.uint8)).astype(bool)
                     for edge, side in zip(curb_edges, measured_sides))

    def _update_rgb_preview(self, observations, proposed):
        observed = self.seen.copy()
        for observation in observations:
            direct = getattr(observation, "observed", None)
            if direct is not None and len(direct):
                cells, _ = self._depth_cells(direct)
                observed |= cells

        # A range return can belong to an unclassified surface. Only a mapped
        # road, curb or raised cell settles a provisional RGB boundary.
        guard = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 3))
        self.depth_observed = cv2.dilate(observed.astype(np.uint8), guard).astype(bool)
        self.depth_mapped = cv2.dilate(self.seen.astype(np.uint8), guard).astype(bool)
        if len(proposed):
            _, points = self._depth_cells(proposed)
            self.rgb_preview_curbs = points[~self.sample_ground(self.depth_mapped, points)]

    def _visible_sides(self, yellow, white, kerbs, center, slope):
        # Use the in-lane paint on each side before considering its outer kerb.
        edges = np.concatenate(kerbs)
        if len(edges):
            white = [w for w in white if np.min(abs(edges-w)) > .14]
        pair = self._choose_boundaries(yellow,white,center)
        if pair and pair[2] >= .8:
            return pair[0], pair[1], "paint", "paint"
        choices = []
        normal_scale = np.hypot(1.,slope)
        for sign, kerb in ((1,kerbs[0]),(-1,kerbs[1])):
            expected = center + sign*self.lane_width/2*normal_scale
            paint = [] if self.depth_only_curbs and sign < 0 else yellow+white
            for kind, candidates in (("paint",paint),("curb",kerb)):
                usable = [y for y in candidates if sign*(y-center) > .16 and abs(y-expected) <= 1.45*normal_scale]
                if usable:
                    y = min(usable,key=lambda y:abs(y-expected))
                    choices.append((y,kind))
                    break
            else:
                choices.append((np.nan,""))
        (left,lk),(right,rk) = choices
        width_limit = (1.8 if lk==rk=="curb" else 1.45)*self.lane_width*normal_scale
        if left-right > width_limit:
            if lk == "paint" and rk == "curb":
                right,rk = np.nan,""
            else:
                left,lk = np.nan,""
        return left,right,lk,rk

    def _wheel_lane(self, yellow, white, image_edges, *, curb_completion=None, depth_curbs=()):
        deferred = self.depth_only_curbs or curb_completion is not None or bool(depth_curbs)
        if self.depth_only_curbs:
            curb_edges = (np.zeros_like(self.seen), np.zeros_like(self.seen))
        else:
            curb_edges = self._curb_edges(image_edges, defer_distance=deferred)
        if self.depth_only_curbs or depth_curbs:
            curb_edges = self._merge_depth_curbs(curb_edges, depth_curbs)
        on_road = self.pavement
        painted = on_road & np.roll(on_road,2,axis=1) & np.roll(on_road,-2,axis=1)
        yellow = yellow & painted
        white = white & painted
        self.yellow_lane_mask = yellow
        self.white_lane_mask = white
        if self.depth_only_curbs:
            self.markings = (yellow, white)
        if curb_completion is not None and not self.depth_only_curbs:
            curb_completion(self)
        if deferred and self.curb_filter.distance is None:
            self.curb_filter.set_obstacles(self.curb_filter.obstacle)
        self.sections = []
        for i in range(self.forward_start+1,len(self.xs)-1,4):
            marks = [_runs(mask[i-1:i+2].sum(axis=0)>=2,self.ys) for mask in (yellow,white)]
            kerbs = [self.ys[mask[i]] for mask in curb_edges]
            self.sections.append((float(self.xs[i]), marks, kerbs))
        self.lane_limit_x = np.inf
        return self.fit_wheel_lane()

    def fit_wheel_lane(self, retained=None, used=None, single_widths=None):
        """Fit measured rails. A recent measured width can move the single-side centre only."""
        raw, sources, half_widths = [], [], []
        center = 0.
        slope = 0.
        narrow_since = None
        for row, (x, marks, kerbs) in enumerate(self.sections):
            if x >= self.lane_limit_x:
                break
            if len(raw) >= 2:
                # A switch from a pair to one side changes the target offset.
                # Predict the bend from motion of the same observed boundaries.
                dx = raw[-1][0]-raw[-2][0]
                gradients = [(raw[-1][j]-raw[-2][j])/dx for j in (1,2)
                             if np.isfinite(raw[-1][j]+raw[-2][j]) and sources[-1][j-1]==sources[-2][j-1]]
                if gradients:
                    slope = np.clip(np.mean(gradients),-2.,2.)
            predicted = center + slope*min(x-raw[-1][0],1.6) if raw else center
            left,right,lk,rk = self._visible_sides(*marks,kerbs,predicted,slope)
            if retained and row in retained:
                sides = [(left,lk),(right,rk)]
                scale = np.hypot(1.,slope)
                changes = {}
                for side, (y, kind) in retained[row].items():
                    sign = 1 if side == 0 else -1
                    current, material = sides[side]
                    if material:
                        difference = y - current
                        if (kind != material or not .04 <= abs(difference) <= .24 or
                                (kind == "curb" and sign*difference > 0) or
                                (lk and rk and left-right < self.minimum_width*scale + .15)):
                            continue
                        y = current + .25 * difference
                    else:
                        expected = predicted + sign * self.lane_width / 2 * scale
                        if abs(y - expected) > .9 * scale:
                            continue
                    sides[side] = (y, kind)
                    changes[side, x, y] = bool(material)
                width = sides[0][0] - sides[1][0]
                if not np.isfinite(width) or self.minimum_width*scale <= width <= 1.55*self.lane_width*scale:
                    (left,lk),(right,rk) = sides
                    if used is not None:
                        used.update(changes)
            if not (lk or rk):
                continue
            half_width = self.single_offset
            if lk and rk:
                if left-right < self.minimum_width:
                    if narrow_since is not None and x-narrow_since <= 1.7:
                        if retained is None:
                            self.lane_limit_x = narrow_since
                        break
                    narrow_since = x
                    continue
                target = (left+right)/2
                weight = 1. if lk == rk == "paint" else .76
            else:
                if single_widths and row in single_widths:
                    pair, observed_y, estimate = single_widths[row]
                    if pair == (lk, rk) and abs(observed_y - (left if lk else right)) <= .18:
                        half_width = max(half_width, estimate)
                cross_offset = half_width*np.hypot(1.,slope)
                target = left-cross_offset if lk else right+cross_offset
                weight = .56 if "paint" in (lk,rk) else .49
            narrow_since = None
            raw.append((x,left,right,target,weight))
            sources.append((lk,rk))
            half_widths.append(half_width)
            center = target
        if len(raw) < 3:
            return Lane((),(),(),0.)

        data = np.asarray(raw)
        # Drop a leading single-side-only prefix (e.g. far opposite-lane edge across a
        # side opening) when it jumps >1.2 m laterally into a paired-boundary lane ahead.
        jumps = np.flatnonzero(np.abs(np.diff(data[:, 3])) > 1.2)
        for jump in jumps:
            cut = int(jump) + 1
            if np.all(data[:cut, 4] < .7) and np.sum(data[cut:, 4] >= .76) >= 4:
                raw = raw[cut:]
                sources = sources[cut:]
                half_widths = half_widths[cut:]
                data = data[cut:]
                break
        if len(raw) < 3:
            return Lane((),(),(),0.)
        # Get the local normal and curvature of the boundaries in metres. At
        # fixed x, a normal offset d between two tangents is d*hypot(1,dy/dx).
        keep, shape = self._fit_targets(data[:,0],data[:,3],data[:,4])
        idx = np.flatnonzero(keep)
        x,l,r,targets,weights = data[idx].T
        slope = shape.deriv()(x)
        normal_scale = np.hypot(1.,slope)
        curvature = shape.deriv(2)(x)/normal_scale**3
        single_curb = np.array([sources[j] in (("curb",""),("","curb")) for j in idx])
        bend = np.clip((abs(np.arctan(slope))-.22)/.36,0.,1.)
        allowance = single_curb*bend*self.vehicle.curb_tracking_allowance_m
        offset = (self.vehicle.boundary_offset(curvature)+allowance)*normal_scale
        desired = np.maximum(offset, np.asarray(half_widths)[idx]*normal_scale)
        has_l,has_r = np.isfinite(l),np.isfinite(r)
        too_narrow = has_l & has_r & (l-r < 2*self.vehicle.boundary_offset(curvature,minimum=True)*normal_scale)
        if too_narrow.any():
            stop = np.flatnonzero(too_narrow)[0]
            if retained is None:
                self.lane_limit_x = min(self.lane_limit_x, x[stop])
            idx,x,l,r,targets,weights,offset,desired,has_l,has_r = (
                a[:stop] for a in (idx,x,l,r,targets,weights,offset,desired,has_l,has_r))
        if len(x) < 3:
            return Lane((),(),(),0.)
        offset = np.where(has_l & has_r,np.minimum(offset,(l-r)/2),offset)
        targets = np.where(~has_r,l-desired,np.where(~has_l,r+desired,targets))
        use, model = self._fit_targets(x,targets,weights)
        x,l,r,offset = x[use],l[use],r[use],offset[use]
        fitted = model(x)
        learned = np.asarray(half_widths)[idx[use]] > self.single_offset + .02
        if learned.any():
            # A single global quadratic can favour the far end of a changing
            # road over a well-observed local width. Smooth the nearby residual
            # over a compact metric window before applying physical limits.
            delta = (x[:, None] - x) / 3.2
            kernel = np.maximum(0., 1. - delta**2)**2
            residual = np.where(learned, targets[use]-fitted, 0.)
            fitted += np.clip(kernel @ residual / kernel.sum(axis=1), -.35, .35)
        y = np.clip(fitted, np.where(np.isfinite(r),r+offset,-np.inf),
                    np.where(np.isfinite(l),l-offset,np.inf))
        xy = tuple((float(a),float(b)) for a,b in zip(x,y))
        left = tuple((float(a),float(b)) for a,b in zip(x,l) if np.isfinite(b))
        right = tuple((float(a),float(b)) for a,b in zip(x,r) if np.isfinite(b))
        span = np.hypot(np.diff(x),np.diff(y)).sum()
        quality = weights[use].mean()*min(1.,span/7.)*(1. if x[0]<7 else .72)
        return Lane(xy,left,right,float(quality),boundary_sources=tuple(sources[j] for j in idx[use]))

    @staticmethod
    def _fit_targets(xs, targets, weights):
        """Fit in metric coordinates, excluding discontinuous marking fragments."""
        keep = np.ones(len(xs), dtype=bool)
        for _ in range(2):
            degree = 2 if keep.sum() >= 5 else 1
            model = np.polynomial.Polynomial.fit(xs[keep], targets[keep], degree, w=weights[keep])
            refined = abs(model(xs) - targets) < 0.78
            if refined.sum() < 3:
                break
            keep = refined
        return keep, model

    def _fit_center(self, samples):
        values = np.asarray(samples,dtype=np.float64)
        keep, model = self._fit_targets(values[:,0],(values[:,1]+values[:,2])*.5,values[:,3])
        return values[keep],model

    def _stop_position(self, white, model, sample_x):
        centers = model(self.xs)
        stripe = abs(self.grid_y - centers[:, None]) <= 0.49 * self.lane_width
        covered = (stripe & white).sum(axis=1) / np.maximum(stripe.sum(axis=1), 1)
        usable = (covered >= self.stop_fraction) & (self.xs <= sample_x + 1.5)
        starts = np.flatnonzero(np.diff(np.r_[False, usable, False]) == 1)
        for low, high in zip(starts[::2], starts[1::2]):
            # A real thin transverse stripe can occupy just one metric row.
            if high - low >= 2 or covered[low] >= max(0.78, self.stop_fraction):
                return float(self.xs[low])
        return None

    def extract(self, hsv, camera, *, detect_stop=True, native_image=None, side_views=(), curb_completion=None,
                depth_curbs=(), rgb_preview_curbs=None) -> Lane:
        self.finish_crosswalk = None
        self.depth_curb_cells = self.depth_raised_cells = 0
        self.depth_obstacle_points = None
        self.depth_contact_mask = None
        self.depth_observed = None
        self.depth_mapped = None
        self.rgb_preview_curbs = None
        self.surface_camera = camera
        self.surface_image = None if self.depth_only_curbs else native_image
        yellow, white, asphalt = self._metric_masks(hsv, camera, side_views)
        if self.depth_only_curbs:
            if self.rgb_map_range is not None:
                self.rgb_map = self._primary_camera_map(yellow, self._image_edges(hsv, native_image))
            if native_image is not None:
                self.finish_crosswalk = crosswalk_band(native_image, camera)
            lane = self._wheel_lane(yellow, white, None, depth_curbs=depth_curbs)
            if rgb_preview_curbs is not None or self.rgb_map is not None:
                self.rgb_preview_curbs = np.empty((0, 2), np.float32)
                self._update_rgb_preview(depth_curbs, () if rgb_preview_curbs is None else rgb_preview_curbs)
            return lane
        if self.vehicle is not None:
            band = None
            if native_image is not None:
                band = crosswalk_band(native_image, camera)
                self.finish_crosswalk = band
                if band and self.transverse_white is not None:
                    # Zebra edges can look like parallel lane lines. Remove wide
                    # white patches only inside the observed crossing footprint.
                    broad = cv2.morphologyEx(self.transverse_white.astype(np.uint8), cv2.MORPH_OPEN,
                                             np.ones((1, 5), np.uint8))
                    broad = cv2.dilate(broad, np.ones((3, 3), np.uint8)).astype(bool)
                    crossing = ((self.grid_x >= band[0] - .7) & (self.grid_x <= band[1] + .7)
                                & (abs(self.grid_y) <= 3.5))
                    white = white & ~(crossing & broad)
            # Detect the contact contrast at image resolution before the
            # ground projection magnifies or skips a distant one-pixel rim.
            metric_edges = self._image_edges(hsv, native_image)
            lane = self._wheel_lane(yellow, white, metric_edges, curb_completion=curb_completion,
                                    depth_curbs=depth_curbs)
            if not detect_stop:
                return lane
            stop_x = None
            if lane.center:
                xs, ys = np.asarray(lane.center).T
                stop_white = white if self.transverse_white is None else self.transverse_white
                stop_x = self._stop_position(stop_white, lambda x: np.interp(x, xs, ys), xs[-1])
            source = "stop_line" if stop_x is not None else None
            # The near edge of a visible zebra crossing is a yielding boundary
            # when the stop stripe is missing or farther away.
            if band and (stop_x is None or band[0] < stop_x):
                stop_x = band[0]
                source = "crosswalk_edge"
            return replace(lane, stop_x=stop_x, stop_source=source, crosswalk_x=sum(band) / 2 if band else None)
        stop_white = white if self.transverse_white is None else self.transverse_white
        samples = []
        center = 0.0
        for i in range(1, len(self.xs) - 1, 4):
            yellow_row = yellow[i - 1:i + 2].sum(axis=0) >= 2
            white_row = white[i - 1:i + 2].sum(axis=0) >= 2
            boundary = self._choose_boundaries(
                _runs(yellow_row, self.ys), _runs(white_row, self.ys), center
            )
            if boundary is None:
                continue
            left, right, support = boundary
            center = (left + right) * 0.5
            middle = abs(self.ys - center) < 0.7
            if middle.any() and asphalt[i, middle].mean() < 0.40:
                support *= 0.66
            samples.append((float(self.xs[i]), left, right, support))
        if len(samples) < 3:
            return Lane((), (), (), 0.0, None)
        values, model = self._fit_center(samples)
        xs = values[:, 0]
        width = float(np.clip(np.median(values[:, 1] - values[:, 2]),
                              self.lane_width * 0.65, self.lane_width * 1.45))
        ys = model(xs)
        centerline = tuple((float(x), float(y)) for x, y in zip(xs, ys))
        left = tuple((float(x), float(y + width * 0.5)) for x, y in zip(xs, ys))
        right = tuple((float(x), float(y - width * 0.5)) for x, y in zip(xs, ys))
        distance_support = min(1.0, (xs[-1] - xs[0]) / 8.0)
        near_support = 1.0 if xs[0] < 7 else 0.72
        confidence = float(min(1.0, values[:, 3].mean() * distance_support * near_support))
        stop_x = self._stop_position(stop_white, model, xs[-1]) if detect_stop else None
        return Lane(centerline, left, right, confidence, stop_x)
