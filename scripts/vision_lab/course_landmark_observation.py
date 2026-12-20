"""Measure an approach stop stripe in the exposed front camera frame."""

import cv2
import numpy as np

from .contracts import CameraModel, Lane
from .perception_geometry import crosswalk_band, ground_to_image


_UNMEASURED = object()


def observe_stop_line(image: np.ndarray, camera: CameraModel, lane: Lane | None = None, *,
                      crosswalk_band_m=_UNMEASURED) -> float | None:
    """Return body-centre x [m] at y=0 on the painted stripe centre, or None.

    The isolated transverse stripe must precede a visible zebra crossing. An
    already measured band from the same front image and camera can be reused.
    Neither the crossing itself nor a stop position retained by a tracker is
    a measurement of this stripe.
    """
    if image is None or camera is None or image.shape != (camera.height, camera.width, 3):
        return None
    band = crosswalk_band(image, camera) if crosswalk_band_m is _UNMEASURED else crosswalk_band_m
    if band is None:
        return None
    near, far = band
    if not (3.0 <= near <= 20.0 and far - near >= 1.0):
        return None

    # Sample the gap in front of the zebra. Use only stripes with visible
    # asphalt on BOTH longitudinal sides, including at the camera's near limit.
    xs = np.arange(max(3.05, near - 5.0), min(16.8, near - .25), .05, dtype=np.float32)
    if len(xs) < 10:
        return None
    mid_y = 0.0
    if lane is not None and lane.center:
        lane_x, lane_y = np.asarray(lane.center).T
        mid_y = float(np.clip(np.interp(near - 1.6, lane_x, lane_y), -.8, .8))
    ys = np.linspace(mid_y - 1.12, mid_y + 1.12, 15, dtype=np.float32)
    x, y = np.meshgrid(xs, ys, indexing="ij")
    u, v = ground_to_image(camera, x, y)
    samples = cv2.remap(image, u.astype(np.float32), v.astype(np.float32), cv2.INTER_LINEAR)
    hsv = cv2.cvtColor(samples, cv2.COLOR_BGR2HSV)
    white = (hsv[:, :, 1] < 65) & (hsv[:, :, 2] > 175)
    asphalt = (hsv[:, :, 1] < 80) & (hsv[:, :, 2] < 155)
    asphalt &= (u >= 1) & (u < camera.width - 1) & (v >= 1) & (v < camera.height - 1)

    # A slightly oblique stripe does not occupy one common forward row. Find
    # its midpoints independently across the lane before fitting the line.
    hits = []
    for col, lateral in enumerate(ys):
        edges = np.flatnonzero(np.diff(np.r_[False, white[:, col], False]))
        centers = []
        for lo, hi in edges.reshape(-1, 2):
            if not (2 <= hi - lo <= 17 and lo >= 2 and hi + 2 <= len(xs)):
                continue
            if asphalt[max(0, lo-5):lo, col].any() and asphalt[hi:hi+5, col].any():
                centers.append(.5 * float(xs[lo] + xs[hi-1]))
        if len(centers) == 1:
            hits.append((lateral, centers[0]))
    if len(hits) < 11:
        return None
    lateral, forward = np.asarray(hits).T
    slope, intercept = np.polyfit(lateral, forward, 1)
    inliers = np.abs(forward - (intercept + slope * lateral)) <= .17
    if inliers.sum() < 11 or np.ptp(lateral[inliers]) < 1.65:
        return None
    slope, intercept = np.polyfit(lateral[inliers], forward[inliers], 1)
    if abs(slope) > .40 or not (3.25 <= intercept <= 16.0 and .65 <= near - intercept <= 3.5):
        return None
    return float(intercept)
