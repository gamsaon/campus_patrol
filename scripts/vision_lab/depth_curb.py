"""Measure raised curb steps from a registered optical-Z depth image."""

from dataclasses import dataclass
from math import cos, hypot, sin

import cv2
import numpy as np

from .contracts import CameraModel
from .perception_geometry import ground_to_image, outlet_asphalt


@dataclass(frozen=True)
class DepthCurbs:
    contacts: np.ndarray
    raised: np.ndarray
    ground: np.ndarray | None = None
    ground_plane: tuple[float, float, float] | None = None
    confirmed_rgb: np.ndarray | None = None
    observed: np.ndarray | None = None
    outlet_ground_count: int = 0
    outlet_support: np.ndarray | None = None
    # Per contact: step height, fraction of directly sampled plane vertices, low face Z.
    measurements: np.ndarray | None = None


def exposure_key(message):
    stamp = message.header.stamp
    return stamp.sec, stamp.nanosec


def decode_depth(message, camera):
    """Decode an aligned 16UC1 ROS image to metres, respecting row padding."""
    width, height = message.width, message.height
    if (message.encoding != "16UC1" or (width, height) != (camera.width, camera.height)
            or width < 1 or height < 1 or message.step < 2 * width
            or len(message.data) < height * message.step):
        return None
    order = ">u2" if message.is_bigendian else "<u2"
    raw = np.ndarray((height, width), dtype=order, buffer=bytes(message.data),
                     strides=(message.step, 2))
    return raw.astype(np.float32) * np.float32(.001)


_CELL_M = .14
_X0, _Y0 = -2.8, -18.2
_ROWS, _COLS = 178, 260
_MIN_STEP, _MAX_STEP = .06, .28


def _camera_points(depth_m, camera, *, with_pixels=False):
    """Use the same pitch, roll and yaw convention as project_ground."""
    stride = 2 if not with_pixels and min(depth_m.shape) >= 420 else 1
    pixels = depth_m[::stride, ::stride]
    v, u = np.nonzero(np.isfinite(pixels) & (pixels >= .35) & (pixels <= 20.))
    forward = pixels[v, u].astype(np.float32)
    left = ((camera.cx - u * stride) / camera.fx).astype(np.float32) * forward
    up = ((camera.cy - v * stride) / camera.fy).astype(np.float32) * forward
    c, s = cos(camera.roll_rad), sin(camera.roll_rad)
    left, up = c * left - s * up, s * left + c * up
    c, s = cos(camera.pitch_rad), sin(camera.pitch_rad)
    ahead, z = c * forward + s * up, camera.height_m - s * forward + c * up
    c, s = cos(camera.yaw_rad), sin(camera.yaw_rad)
    points = camera.camera_x_m + c * ahead - s * left, camera.camera_y_m + s * ahead + c * left, z
    return (*points, v, u) if with_pixels else points


def _ground_samples(depth_m, camera):
    """Rasterize actual 3D samples and fill only sub-20 cm sampling gaps."""
    x, y, z = _camera_points(depth_m, camera)
    i = np.floor((x - _X0) / _CELL_M).astype(np.int32)
    j = np.floor((y - _Y0) / _CELL_M).astype(np.int32)
    use = (i >= 0) & (i < _ROWS) & (j >= 0) & (j < _COLS) & (abs(z) < 2.2)
    if not use.any():
        return None
    i, j = i[use], j[use]
    # All four oriented plane fits are local. Keep the observed bounding box
    # plus a halo for the largest probe, sub-cell filling and connectivity.
    imin, imax = max(0, int(i.min()) - 8), min(_ROWS, int(i.max()) + 9)
    jmin, jmax = max(0, int(j.min()) - 8), min(_COLS, int(j.max()) + 9)
    shape = imax - imin, jmax - jmin
    keys = (i - imin) * shape[1] + j - jmin
    counts = np.bincount(keys, minlength=shape[0] * shape[1])
    samples = np.stack([np.bincount(keys, p[use], minlength=len(counts)) for p in (x, y, z, z*z)], axis=1)
    samples /= counts.clip(min=1)[:, None]
    # Cells that mix several height layers usually hit a wall or the upright curb face.
    direct = ((counts > 0) & (samples[:, 3] - samples[:, 2]**2 <= .033**2)).reshape(shape)
    if not direct.any():
        return None
    gap, nearest = cv2.distanceTransformWithLabels((~direct).astype(np.uint8), cv2.DIST_L2, 5,
                                                  labelType=cv2.DIST_LABEL_PIXEL)
    lookup = np.zeros((len(counts) + 1, 3), np.float32)
    lookup[nearest[direct]] = samples[direct.ravel(), :3]
    xyz = lookup[nearest]
    xyz[gap * _CELL_M > .2] = np.nan
    return xyz, direct, slice(imin, imax), slice(jmin, jmax)


def _shift(values, di, dj):
    """Read the neighbor at (+di,+dj) with NaNs outside the raster."""
    shifted = np.full_like(values, np.nan)
    rows, cols = values.shape[:2]
    i0, i1 = max(-di, 0), min(rows - di, rows)
    j0, j1 = max(-dj, 0), min(cols - dj, cols)
    shifted[i0:i1, j0:j1] = values[i0+di:i1+di, j0+dj:j1+dj]
    return shifted


def _front_ground_plane(xyz, direct):
    # The lower, near-center returns are the best ground reference. Reject
    # bonnet and upright returns before fitting road grade and crossfall.
    x, y, z = np.moveaxis(xyz, -1, 0)
    near = direct & (x >= 2.3) & (x <= 5.5) & (abs(y) < 1.) & (abs(z) < .90)
    x, y, z = x[near], y[near], z[near]
    if len(x) < 18 or np.ptp(x) < .8 or np.ptp(y) < .6:
        return None
    design = np.column_stack((x, y, np.ones_like(x)))
    plane = np.linalg.lstsq(design, z, rcond=None)[0]
    residual = z - design @ plane
    inlier = abs(residual - np.median(residual)) < .045
    if np.count_nonzero(inlier) < max(14, .6 * len(x)):
        return None
    plane = np.linalg.lstsq(design[inlier], z[inlier], rcond=None)[0]
    return tuple(map(float, plane)) if np.linalg.norm(plane[:2]) <= .34 else None


def _outlet_ground(xyz, unknown, labels, contact, raised, residual, camera, image):
    """Classify measured low surfaces disconnected from the near-lane seed."""
    result = np.zeros_like(unknown)
    if (image.shape != (camera.height, camera.width, 3) or image.dtype != np.uint8
            or not unknown.any() or not raised.any()):
        return result
    # The component must meet the low side of a physical step. Compare
    # heights relative to the incoming road grade across the curb.
    window = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    high = cv2.dilate(np.where(raised, residual, -10.).astype(np.float32), window)
    rim = cv2.dilate(contact.astype(np.uint8), window).astype(bool)
    low = (rim & (high - residual >= .055) & (high - residual <= .30)
           & (residual >= -.14) & (residual <= .085))
    if not (low & unknown).any():
        return result

    i, j = np.nonzero(unknown)
    x, y, z = xyz[i, j].T
    u, v = ground_to_image(camera, x, y, ground_z=z)
    u, v = np.rint(u).astype(int), np.rint(v).astype(int)
    inside = (u >= 0) & (u < camera.width) & (v >= 0) & (v < camera.height)
    i, j = i[inside], j[inside]
    if not len(i):
        return result
    bgr = image[v[inside], u[inside]][:, None, :]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    asphalt = outlet_asphalt(bgr, hsv).ravel()
    ids = labels[i, j]
    counts = np.bincount(ids)
    road = np.bincount(ids[asphalt], minlength=len(counts))
    witnesses = np.bincount(ids[asphalt & low[i, j]], minlength=len(counts))
    accepted = (counts >= 40) & (road >= .60 * counts) & (witnesses >= 6)
    # Within an accepted component keep actual asphalt and adjacent paint.
    # A grass patch connected at the same elevation must stay unknown.
    result[i, j] = asphalt & accepted[ids]
    near_road = cv2.dilate(result.astype(np.uint8), window).astype(bool)
    h, s, val = hsv[:, 0, :].T
    paint = ((s < 84) & (val > 98)) | ((h >= 15) & (h <= 43) & (s >= 60) & (val >= 78))
    result[i, j] |= paint & near_road[i, j] & accepted[ids]
    return result


def _outlet_pixel_support(depth_m, camera, outlet_labels, heights, i_slice, j_slice, plane):
    """Cover the space between adjacent sensor rows measuring the same low surface."""
    x, y, z, v, u = _camera_points(depth_m, camera, with_pixels=True)
    i = np.floor((x - _X0) / _CELL_M).astype(int) - i_slice.start
    j = np.floor((y - _Y0) / _CELL_M).astype(int) - j_slice.start
    h, w = outlet_labels.shape
    inside = (i >= 0) & (i < h) & (j >= 0) & (j < w)
    inside &= abs(z - heights[i.clip(0, h - 1), j.clip(0, w - 1)]) <= .045
    labels = np.zeros(depth_m.shape, np.int32)
    labels[v[inside], u[inside]] = outlet_labels[i[inside], j[inside]]
    rows, cols = np.nonzero((labels[:-1] != 0) & (labels[:-1] == labels[1:]))
    points = np.empty((*depth_m.shape, 3), np.float32)
    points[v, u] = np.column_stack((x, y, z))
    near = points[rows + 1, cols]
    delta = points[rows, cols] - near
    span = np.hypot(delta[:, 0], delta[:, 1])
    height_jump = delta[:, 2] - plane[0] * delta[:, 0] - plane[1] * delta[:, 1]
    valid = (span > .065) & (span <= .50) & (abs(height_jump) < .045)
    # Finite neighbour support ends at each native missing ray, curb and
    # component boundary. Never extrapolate beyond the two measurements.
    fractions = np.array([.25, .50, .75], np.float32)[None, :, None]
    between = near[valid, None, :2] + delta[valid, None, :2] * fractions
    return between.reshape(-1, 2)


def _ground_component(xyz, direct, contact, raised, plane, front, camera, outlet_image):
    # A link on the expanded raster represents a height-compatible move
    # between neighboring directly measured or locally supported cells.
    # Raised curb samples and the gap between them and the road are closed.
    h, w = direct.shape
    x, y, z = np.moveaxis(xyz, -1, 0)
    open_cells = np.isfinite(z) & ~(contact | raised)
    graph = np.zeros((2*h-1, 2*w-1), np.uint8)
    graph[::2, ::2] = open_cells
    graph[1::2, ::2] = open_cells[:-1] & open_cells[1:] & (abs(np.diff(z, axis=0)) < .059)
    graph[::2, 1::2] = open_cells[:, :-1] & open_cells[:, 1:] & (abs(np.diff(z, axis=1)) < .059)
    count, labels = cv2.connectedComponents(graph, connectivity=4)
    labels = labels[::2, ::2]
    a, b, c = plane
    residual = z - (a*x + b*y + c)
    if front:
        anchor = (x >= 2.3) & (x <= 5.5) & (abs(y) < 1.)
    else:
        # Actual side lenses cannot see the road immediately under the car.
        # Only seed a side component if it matches the front road plane
        # within the nearest lateral strip of the side view.
        anchor = (x >= -1.7) & (x <= 4.8) & (abs(y) <= 4.0)
    seeds = direct & open_cells & anchor & (residual >= -.14) & (residual <= .046)
    connected = np.bincount(labels[seeds], minlength=count) >= 8
    connected[0] = False
    ground = direct & connected[labels]
    outlet_labels = None
    if not front and outlet_image is not None:
        unknown = direct & (labels != 0) & ~ground
        outlet = _outlet_ground(xyz, unknown, labels, contact, raised, residual, camera, outlet_image)
        if outlet.any():
            ground |= outlet
            outlet_labels = np.where(outlet, labels, 0)
    return ground, outlet_labels


def _hint_neighborhood(candidates, i_slice, j_slice, shape):
    points = np.asarray(candidates, dtype=np.float32).reshape(-1, 2)
    points = points[np.isfinite(points).all(axis=1)]
    i = np.floor((points[:, 0] - _X0) / _CELL_M) - i_slice.start
    j = np.floor((points[:, 1] - _Y0) / _CELL_M) - j_slice.start
    inside = (i >= 0) & (i < shape[0]) & (j >= 0) & (j < shape[1])
    if not inside.any():
        return None
    hints = np.zeros(shape, np.uint8)
    hints[i[inside].astype(int), j[inside].astype(int)] = 1
    # Allow for the RGB footprint projection and the 14 cm map discretization.
    return cv2.dilate(hints, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))).astype(bool)


def _confirm_rgb_step(edge, hints, step, direct, di, dj):
    # A proposed RGB edge cannot fill missing Depth. Both flanks at the
    # step must contain actual unclipped depth returns, and neighboring
    # ground/raised pairs must agree on which side is high.
    observed = ((_shift(direct, di, dj) > 0.)
                & (_shift(direct, -di, -dj) > 0.))
    supported = edge & observed & hints
    confirmed = np.zeros_like(edge)
    window = np.ones((5, 5), np.uint8)
    for sign in (-1, 1):
        same_step = supported & (sign * step > 0.)
        nearby = cv2.filter2D(same_step.astype(np.uint8), -1, window, borderType=cv2.BORDER_CONSTANT)
        confirmed |= same_step & (nearby >= 3)
    return confirmed


def detect_depth_curbs(depth_m: np.ndarray, camera: CameraModel, *, include_ground=False,
                       ground_plane=None, curb_candidates=(), candidates_only=False,
                       include_observed=False, outlet_image=None, measure_steps=False) -> DepthCurbs:
    """Measure curb geometry, with optional direct XY coverage of ground and raised surfaces."""
    empty = np.empty((0, 2), np.float32)
    confirm_rgb = candidates_only or len(curb_candidates) > 0
    observed = empty if include_observed else None
    if (depth_m.shape != (camera.height, camera.width) or min(depth_m.shape) < 8
            or not np.isfinite([camera.fx, camera.fy, camera.cx, camera.cy,
                                camera.height_m, camera.pitch_rad, camera.yaw_rad,
                                camera.roll_rad, camera.camera_x_m, camera.camera_y_m]).all()
            or min(camera.fx, camera.fy, camera.height_m) <= 0.):
        return DepthCurbs(empty, empty, empty if include_ground else None,
                          confirmed_rgb=empty if confirm_rgb else None, observed=observed)
    samples = _ground_samples(depth_m, camera)
    if samples is None:
        return DepthCurbs(empty, empty, empty if include_ground else None,
                          confirmed_rgb=empty if confirm_rgb else None, observed=observed)
    xyz, direct, i_slice, j_slice = samples
    if include_observed:
        # Filled neighbours support the step fit but never claim sensor coverage.
        # Discard returns from the body/bonnet while preserving low and raised ground.
        bx, by = xyz[..., 0], xyz[..., 1]
        body = (bx >= -2.25) & (bx < 2.6) & (abs(by) <= 1.05)
        observed = xyz[direct & ~body, :2]
    x = _X0 + (np.arange(_ROWS, dtype=np.float32)[i_slice, None] + .5) * _CELL_M
    y = _Y0 + (np.arange(_COLS, dtype=np.float32)[None, j_slice] + .5) * _CELL_M
    contact, raised = np.zeros_like(direct), np.zeros_like(direct)
    independent = np.zeros_like(direct) if confirm_rgb else None
    hints = _hint_neighborhood(curb_candidates, i_slice, j_slice, direct.shape) if confirm_rgb else None
    actual = direct.astype(np.float32) if hints is not None else None
    if measure_steps:
        actual = direct.astype(np.float32)
        metrics = np.zeros((*direct.shape, 3), np.float32)
    for di, dj in ((0, 1), (1, 0), (1, 1), (1, -1)):
        length = hypot(di, dj)
        normal = np.array([di, dj], np.float32) / length
        # Extrapolate a two-dimensional plane from each observed flank.
        # In a downslope or banked turn the closest samples often sit at
        # different forward and lateral positions within their raster cells.
        gradients, center_height = [], []
        for sign in (-1, 1):
            ni, nj = sign * di, sign * dj
            near = _shift(xyz, ni, nj)
            a = _shift(xyz, 3 * ni - 2 * dj, 3 * nj + 2 * di) - near
            b = _shift(xyz, 3 * ni + 2 * dj, 3 * nj - 2 * di) - near
            nx = a[..., 1] * b[..., 2] - a[..., 2] * b[..., 1]
            ny = a[..., 2] * b[..., 0] - a[..., 0] * b[..., 2]
            nz = a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]
            dx, dy = x - near[..., 0], y - near[..., 1]
            ds = -(normal[0] * dx + normal[1] * dy) * sign
            valid = (abs(nz) >= .022) & (ds >= .045) & (ds <= .30)
            mx = np.divide(-nx, nz, out=np.full_like(nz, np.nan), where=valid)
            my = np.divide(-ny, nz, out=np.full_like(nz, np.nan), where=valid)
            gradients.append((mx, my))
            center_height.append(near[..., 2] + dx * mx + dy * my)
        step = center_height[1] - center_height[0]
        contrast = abs(step)
        (ax, ay), (bx, by) = gradients
        good = ((contrast >= _MIN_STEP) & (contrast <= _MAX_STEP)
                & (ax*ax + ay*ay <= .27**2) & (bx*bx + by*by <= .27**2)
                & ((ax-bx)**2 + (ay-by)**2 <= .18**2))
        contrast = np.where(good, contrast, np.float32(-1))
        edge = good & (contrast >= _shift(contrast, di, dj)) & (contrast > _shift(contrast, -di, -dj))
        # Link nearby witnesses for confidence and return only measured step cells.
        connected = cv2.dilate(edge.astype(np.uint8), np.ones((3, 3), np.uint8))
        n, labels, stats, _ = cv2.connectedComponentsWithStats(connected)
        if n <= 1:
            continue
        keep = (np.bincount(labels[edge], minlength=n) >= 5)
        keep &= (np.hypot(stats[:, cv2.CC_STAT_WIDTH] - 2,
                          stats[:, cv2.CC_STAT_HEIGHT] - 2) * _CELL_M >= .65)
        strict = edge & keep[labels]
        if confirm_rgb:
            independent |= strict
        if hints is not None:
            assisted = _confirm_rgb_step(edge, hints, step, actual, di, dj)
            edge = (strict & hints) | assisted if candidates_only else strict | assisted
        else:
            edge = np.zeros_like(edge) if candidates_only else strict
        if measure_steps:
            # RGB and interpolated cells may help locate the step. Never
            # promote a contact with no real return on either flank.
            edge &= (_shift(actual, di, dj) > 0) & (_shift(actual, -di, -dj) > 0)
            ii, jj = np.nonzero(edge)
            if len(ii):
                count = np.full(len(ii), 2, np.int32)
                for side in (-1, 1):
                    for tangent in (-2, 2):
                        rr = ii + side * 3 * di - tangent * dj
                        cc = jj + side * 3 * dj + tangent * di
                        # A valid two-plane fit guarantees in-bounds support.
                        count += direct[rr, cc]
                quality = count / 6
                better = quality > metrics[ii, jj, 1]
                ii, jj = ii[better], jj[better]
                metrics[ii, jj, 0] = contrast[ii, jj]
                metrics[ii, jj, 1] = quality[better]
                metrics[ii, jj, 2] = np.minimum(center_height[0][ii, jj], center_height[1][ii, jj])
        contact |= edge
        for sign, ((mx, my), intercept) in zip((-1, 1), zip(gradients, center_height)):
            risers = edge & (sign * step > 0)
            # Add only actual returns consistent with the measured raised plane.
            for k in (1, 2, 3):
                ni, nj = k * sign * di, k * sign * dj
                predicted = intercept + _CELL_M * (mx * ni + my * nj)
                z = _shift(xyz[..., 2], ni, nj)
                witness = risers & (abs(z - predicted) <= .045)
                raised |= (_shift(witness.astype(np.float32), -ni, -nj) > 0.) & direct
    i, j = np.nonzero(contact)
    ground = None
    added = 0
    support = None
    if include_ground:
        front = abs(camera.yaw_rad) < .35
        if front:
            ground_plane = _front_ground_plane(xyz, direct)
        if ground_plane is None:
            ground = empty
        else:
            ground_edges = contact | independent if candidates_only else contact
            connected, outlet_labels = _ground_component(xyz, direct, ground_edges, raised, ground_plane,
                                                         front, camera, outlet_image)
            ground = xyz[connected, :2]
            if outlet_labels is not None:
                added = int(np.count_nonzero(outlet_labels))
                support = _outlet_pixel_support(depth_m, camera, outlet_labels, xyz[..., 2],
                                                i_slice, j_slice, ground_plane)
    confirmed = None
    if confirm_rgb:
        rows, cols = np.nonzero(contact if candidates_only else contact & ~independent)
        confirmed = np.column_stack((x[rows, 0], y[0, cols]))
    return DepthCurbs(np.column_stack((x[i, 0], y[0, j])), xyz[raised, :2], ground, ground_plane, confirmed,
                      observed, added, support, metrics[i, j] if measure_steps else None)
