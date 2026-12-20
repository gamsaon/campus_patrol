"""Bound steering target corrections from measured steps and RGB yellow markings."""

from collections import deque

import numpy as np
from scipy.spatial import cKDTree


def project_paint(mask, intrinsics):
    """Ground-plane inverse of the fixed WS5 front camera. Distances from body center."""
    fyaw = np.deg2rad(5.0)
    c, s = np.cos(fyaw), np.sin(fyaw)
    fx, fy, cx, cy = intrinsics
    v, u = np.nonzero(mask[::2, ::2])
    dv = (2 * v - cy) / fy
    z = 1.525 / np.maximum(0.01, s + c * dv)
    return np.c_[1.4 + (c - s * dv) * z, (cx - 2 * u) / fx * z]


class BoundaryFeedback:
    LIMIT = 0.08

    def __init__(self, route, boundaries):
        if (
            boundaries.shape != (len(route), 5)
            or not np.isfinite(boundaries).all()
            or not np.array_equal(boundaries[:, 0], route[:, 0])
        ):
            raise ValueError("Boundary profile and route do not match")
        self.edges = boundaries
        self.route = route
        self.normals = np.c_[-np.sin(route[:, 3]), np.cos(route[:, 3])]
        self.recent = deque(maxlen=3)
        self.last = -np.inf
        self.last_step = None
        self.bias = 0.0
        self.source = "none"
        self.evidence = 0
        self.stamp_ns = self.confirmed_count = 0
        self.min_score = 0.

    def observe(self, observation, index, now):
        from patrol_depth import THRESHOLD
        if observation["stamp_ns"] <= self.stamp_ns:
            return
        self.stamp_ns = observation["stamp_ns"]
        rows = observation["evidence"]
        accepted = rows[(rows[:, 7] == 1) & (rows[:, 6] >= THRESHOLD)
                        & (rows[:, 2] >= .06) & (rows[:, 2] <= .28)]
        if not observation["valid"]:
            accepted = accepted[:0]
        self.confirmed_count = len(accepted)
        self.min_score = float(accepted[:, 6].min()) if len(accepted) else 0.
        paint = project_paint(observation["yellow"], observation["k"])
        pose = observation["pose"]
        # An unsupported new frame must not renew a previous curb correction.
        previous = self.last
        self.observe_points(accepted[:, :2], paint, pose[:2], pose[2], index, now)
        if previous == self.last:
            self.recent.clear()
            self.source = "none"

    def observe_points(self, curbs, paint, pos, yaw, index, now):
        """Require several separate half-meter strips to agree. Reject branches and outliers."""
        stop = min(index + 181, len(self.route))
        if stop - index < 140:
            return
        section = self.route[index:stop, 1:3]
        tree = cKDTree(section)
        c, s = np.cos(yaw), np.sin(yaw)
        rot = np.array([[c, s], [-s, c]])
        values = []
        for name, points, sign in (("curb", curbs, -1), ("yellow", paint, 1)):
            pts = points[
                (points[:, 0] > 3.2) & (points[:, 0] < 11.5) & (abs(points[:, 1]) < 5)
            ]
            if len(pts) < 5:
                continue
            # Camera coordinates use the body center. The odometry estimate uses the rear axle.
            xy = (pts + [1.25, 0.0]) @ rot + pos
            k = tree.query(xy)[1] + index
            width = self.edges[k, 1 if sign > 0 else 2]
            observed = np.sum((xy - self.route[k, 1:3]) * self.normals[k], axis=1)
            delta = observed - sign * width
            ok = (
                (k > index + 30)
                & (k < stop - 1)
                & (width >= 1.1)
                & (width < 2.65)
                & (abs(delta) < 0.52)
                & (abs(self.route[k, 7]) < 0.10)
            )
            bins = k[ok] // 5
            numbers = np.unique(bins)
            if len(numbers) < 5 or np.ptp(numbers) < 5:
                continue
            v = delta[ok]
            estimates = np.array([np.median(v[bins == b]) for b in numbers])
            med = float(np.median(estimates))
            if abs(med) < 0.37 and np.median(abs(estimates - med)) < 0.106:
                values.append((name, med, len(numbers)))
        if not values or (len(values) == 2 and abs(values[0][1] - values[1][1]) > 0.28):
            return
        residual = float(np.mean([x[1] for x in values]))
        source = "both" if len(values) == 2 else values[0][0]
        if now - self.last > 0.30 or (source == "yellow") != (self.source == "yellow"):
            self.recent.clear()
        self.source = source
        self.evidence = sum(x[2] for x in values)
        self.last = now
        self.recent.append(residual)

    def offset(self, index, preview, now, fix_age, error, heading):
        """Translation of the local path normal in meters. No persistent change to the map."""
        dt = 0.04 if self.last_step is None else np.clip(now - self.last_step, 0.0, 0.1)
        self.last_step = now
        span = slice(max(0, index - 10), preview + 46)
        if (
            index < 35
            or preview >= len(self.route) - 140
            or fix_age > 0.45
            or abs(error) > 0.22
            or abs(heading) > 0.12
            or not self.edges[span, 3].all()
            or np.max(abs(self.route[span, 7])) > 0.088
        ):
            self.bias = 0.0
            return 0.0, "guard"
        goal = 0.0
        source = "none"
        if (
            now - self.last <= 0.24
            and len(self.recent) >= 2
            and np.ptp(self.recent) < 0.20
        ):
            residual = np.median(self.recent)
            gain = 0.42 if self.source == "both" else 0.26
            goal = np.clip(
                gain * np.sign(residual) * max(0.0, abs(residual) - 0.025),
                -self.LIMIT,
                self.LIMIT,
            )
            source = self.source
        # Revert to the unmodified preview if observations drop out.
        self.bias += float(
            np.clip((goal - self.bias) * min(1.0, dt / 0.20), -0.10 * dt, 0.10 * dt)
        )
        if abs(self.bias) < 0.0004 and goal == 0:
            self.bias = 0.0
        if source == "none" and self.bias:
            source = "decay"
        return self.bias, source
