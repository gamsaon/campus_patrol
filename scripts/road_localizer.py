"""Front RGB alignment against surveyed 3D keypoints with IMU rotation."""

from functools import lru_cache
from math import cos, sin
from time import monotonic

import cv2
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


def local_contrast(gray):
    """Subtract slowly varying brightness before matching the same view."""
    return cv2.addWeighted(gray, .8, cv2.GaussianBlur(gray, (11, 11), 0.), -.8, 128.)


def normalize_patch(gray):
    """Make local edges comparable when sun and shade swap between visits."""
    a = gray.astype(np.float32)
    mean = cv2.blur(a, (15, 15))
    sigma = np.sqrt(np.maximum(0., cv2.blur(a*a, (15, 15))-mean*mean))
    return np.clip(128.+25.*(a-mean)/(sigma+5.), 0., 255.).astype(np.uint8)


def foreground(depth, uv, expected):
    """Reject a nearer upright surface in the *same* front exposure.

    Depth and the keypoint's projected Z both use optical metres. Unknown
    depth is never evidence of a match. It leaves the visual checks in force.
    """
    x, y = np.rint(uv).astype(int).T
    z = depth[y.clip(0, 479), x.clip(0, 639)]
    height = 1.525-z*(.08715574+(y-240.)/320.*.99619470)
    return ((x >= 0) & (x < 640) & (y >= 0) & (y < 480)
            & (z > .35) & (z < 19.8) & (height > .17) & (height < 2.65)
            & (expected-z > .60+.025*expected))


def depth_support(depth, matched):
    """Check independent, live optical Z against reprojected map inliers.

    Only a strong, spatially spread, forward/backward verified match may
    use this test. Zero/invalid depths and discontinuities don't vote.
    """
    if depth is None or matched is None or len(matched) < 16:
        return False
    finite = np.isfinite(matched).all(axis=1)
    xyz = matched[finite & (matched[:, 2] > 2.) & (matched[:, 2] < 30.)]
    if len(xyz) < 12:
        return False
    u, v = np.rint(xyz[:, :2]/xyz[:, 2, None]*320. + [320., 240.]).astype(int).T
    valid = (u >= 1) & (u < depth.shape[1]-1) & (v >= 1) & (v < depth.shape[0]-1)
    u, v, z = u[valid], v[valid], xyz[valid, 2]
    if len(z) < 12:
        return False
    y, x = np.mgrid[-1:2, -1:2].reshape(2, -1)
    values = depth[v[:, None]+y, u[:, None]+x]
    # Require a majority of the patch to agree at the predicted metric depth.
    agrees = ((np.isfinite(values) & (abs(values-z[:, None]) <=
                                     .12+.02*z[:, None])).sum(axis=1) >= 5)
    if agrees.sum() < max(12, .65*len(matched)):
        return False
    return bool(np.ptp(u[agrees]) >= 150 and np.ptp(v[agrees]) >= 24
                and len(set(zip(u[agrees]//32, v[agrees]//32))) >= 6)


def corresponding_patches(reference, image, src, dst):
    """Check contrast and correlation at candidate matches on the filtered pair."""
    y, x = np.mgrid[-5:6, -5:6].reshape(2, -1)

    def patches(frame, points):
        u, v = np.rint(points).astype(int).T
        patch = frame[(v[:, None]+y).clip(0, frame.shape[0]-1),
                      (u[:, None]+x).clip(0, frame.shape[1]-1)].astype(np.float32)
        return patch - patch.mean(axis=1, keepdims=True)

    a, b = patches(reference, src), patches(image, dst)
    scale = a.std(axis=1)*b.std(axis=1)
    return (scale > 9.) & ((a*b).mean(axis=1) > .50*scale)


def axis(roll, pitch, yaw):
    orient = Rotation.from_euler("xyz", [roll, pitch, yaw]).as_matrix()
    C = (
        orient
        @ Rotation.from_euler("y", 5, degrees=True).as_matrix()
        @ np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]])
    )
    return C, orient @ np.array([1.4, 0.0, 1.525]) + np.array(
        [1.25 * cos(yaw), 1.25 * sin(yaw), 0]
    )


class VisualMap:
    def __init__(self, path):
        self.data = dict(np.load(path))
        v = self.data["poses"]
        self.v = v
        self.tree = cKDTree(np.c_[v[:, 1:3], 3 * np.cos(v[:, 3]), 3 * np.sin(v[:, 3])])
        self.stats = (0, 0.0, 0.0, 0.0)
        self.matched = None
        self.reference_rank = 0
        self.recoveries = self.lateral_steps = 0
        self.early_pairs = self.wide_probes = 0
        self.contrast_matches = 0
        self.paired_matches = self.normalized_matches = self.depth_supported = 0
        self.metric_candidate = None
        self.depth = None
        self.excluded = self.masked_frames = 0
        self.deferred_frames = 0
        self.deadline, self.deferred = None, False
        self.normalized_reference = lru_cache(12)(lambda i: normalize_patch(self.reference(i)[0]))
        self.reference = lru_cache(20)(self._read)
        self.contrast_reference = lru_cache(20)(lambda i: local_contrast(self.reference(i)[0]))

    def _read(self, i):
        x = self.v[i]
        r = x[-1] - self.v[0, -1]
        C, off = axis(x[7], x[8], r)
        (lo, il), (hi, ih) = self.data["idx"][i : i + 2]
        im = cv2.imdecode(self.data["images"][il:ih], cv2.IMREAD_GRAYSCALE)
        kp = self.data["tracks"][lo:hi]
        xyz = (
            np.c_[(kp[:, :2] - [320, 240]) / 320.0, np.ones(len(kp))] * kp[:, 2, None]
        ) @ C.T + off
        return im, kp, xyz

    def _out_of_time(self):
        """Avoid starting more optical-flow searches while the ROS grid waits."""
        if self.deadline is not None and not self.deferred and monotonic() >= self.deadline:
            self.deferred = True
            self.deferred_frames += 1
            self.metric_candidate = None
        return self.deferred

    def match(self, gray, pos, rpy, *, neighbors=1, occluded=False, shoulder=False, depth=None,
              recent_fix=False):
        """Try nearby views of the same road without relaxing the feature tests."""
        self.matched = None
        self.depth = depth
        self.metric_candidate = None
        self.excluded = 0
        self.reference_rank = 0
        yaw = rpy[2]
        C, off = axis(*rpy)
        d, i = self.tree.query([*pos, 3 * cos(yaw), 3 * sin(yaw)], k=neighbors)
        self.stats = (0, 0.0, 0.0, 0.0)
        nearest = int(np.atleast_1d(i)[0])
        distances, indices = np.atleast_1d(d), np.atleast_1d(i)
        filtered = False
        solution = None
        masked = depth is not None and occluded and neighbors > 1
        self.deferred = False
        self.deadline = None
        if masked:
            self.masked_frames += 1
            # One control period for recent matches. Permit more work during
            # sustained loss, below the 95 ms camera submission interval.
            self.deadline = monotonic() + (.040 if recent_fix else .070)
        elif neighbors > 1:
            # The first retry still uses RGB. Do not block a second control
            # period while waiting for the matching depth exposure.
            self.deadline = monotonic() + .040
        for rank, (distance, index) in enumerate(
            zip(distances, indices), 1
        ):
            if distance > 6.0 or (rank > 1 and self._out_of_time()):
                break
            if rank == 2 and distances[0] <= 2.5:
                # Try lighting-invariant tracks as soon as neighbour search
                # starts. Without synchronized depth, two views must agree.
                normalized = normalize_patch(gray)
                solution = self._pair(normalized, pos, rpy, C, off, yaw,
                                      distances, indices, normalized=True)
                if solution is not None:
                    self.normalized_matches += 1
                    self.early_pairs += int(not masked)
                    return solution
                if self._out_of_time():
                    break
                # Reserve one in four depth retries for a displaced view.
                # Do this before the full search spends the frame budget.
                if masked and not recent_fix and self.masked_frames % 4 == 2:
                    self.wide_probes += 1
                    shift = self._lateral(normalized, pos, rpy, C, off, yaw,
                                          self.v[nearest, 4], wide=True)
                    if shift is not None:
                        return shift
                    if self._out_of_time():
                        break
            if rank > 1 and (
                abs(self.v[index, 4] - self.v[nearest, 4]) > 4.5
                or cos(yaw - self.v[index, 3]) < 0.65
            ):
                continue
            solution = self._solve(gray, pos, rpy, C, off, yaw, int(index))
            if solution is not None:
                break
        if solution is None and distances[0] <= 2.5 and not self._out_of_time():
            # Use a filtered retry only after ordinary matching has failed.
            # During tracking loss, allow adjacent views of the same road.
            filtered = True
            contrast = local_contrast(gray)
            for rank, (distance, index) in enumerate(zip(distances[:3], indices[:3]), 1):
                if self._out_of_time():
                    break
                if (distance > 2.5 or cos(yaw-self.v[index, 3]) < .95
                        or abs(self.v[index, 4]-self.v[nearest, 4]) > 4.5):
                    continue
                solution = self._solve(contrast, pos, rpy, C, off, yaw, int(index), contrast=True)
                if solution is not None:
                    break
        # In a stop, give the ROS loop time for new grids between wide searches.
        if (neighbors > 1 and d[0] <= 6. and (solution is None or self.stats[0] < 24)
                and (not masked or (not recent_fix and self.masked_frames % 4 == 0))
                and not self._out_of_time()):
            matched = self.matched
            # A shaded bend can need the same contrast normalization at
            # displaced poses as it did for the original nearby views.
            retry = contrast if (shoulder or masked) and filtered and solution is None else None
            alternative = self._recover(gray, pos, rpy, C, off, yaw, self.v[nearest, 4],
                                        retry=retry)
            # Keep a weak local match if the two 0.95 m search regions
            # overlap. A distant alternative needs two strong keyframes.
            if alternative is not None and (solution is None or
                    np.linalg.norm(alternative-solution) > 2*.95):
                self.recoveries += 1
                return alternative
            self.matched = matched
        if solution is not None:
            self.contrast_matches += int(filtered)
            self.reference_rank = rank
        elif occluded and filtered and not self._out_of_time():
            solution = self._pair(contrast, pos, rpy, C, off, yaw, distances, indices)
            if solution is None and masked and self.metric_candidate is not None:
                # Ordinary matching and the paired alternatives take precedence.
                solution, self.stats, self.matched, self.reference_rank = self.metric_candidate
                self.depth_supported += 1
            if (solution is None and masked and not recent_fix and self.masked_frames % 4 in (1, 3)
                    and not self._out_of_time()):
                solution = self._lateral(contrast, pos, rpy, C, off, yaw, self.v[nearest, 4])
        return solution

    def _pair(self, gray, pos, rpy, C, off, yaw, distances, indices, *, normalized=False):
        """Check two local map views when only part of the road is visible."""
        saved = self.stats
        station = self.v[indices[0], 4]
        views = []
        n = 5 if normalized else 3
        for rank, (distance, index) in enumerate(zip(distances[:n], indices[:n]), 1):
            if self._out_of_time():
                # A partial search could miss a conflicting map view.
                self.stats, self.matched = saved, None
                return None
            if (distance > (3.8 if normalized else 2.5) or cos(yaw-self.v[index, 3]) < .95
                    or abs(self.v[index, 4]-station) > 4.5):
                continue
            corr = self._solve(gray, pos, rpy, C, off, yaw, int(index),
                               contrast="patch" if normalized else True, bidirectional=True)
            if corr is not None:
                views.append((corr, self.stats, self.matched, rank))
        self.stats, self.matched = saved, None
        if normalized and len(views) == 1 and depth_support(self.depth, views[0][2]):
            self.metric_candidate = views[0]
        if (self.metric_candidate is not None and
                any(np.linalg.norm(v[0]-self.metric_candidate[0]) > .20 for v in views)):
            self.metric_candidate = None
        if len(views) < 2 or np.ptp([v[1][3] for v in views]) < .5:
            return None
        if any(np.linalg.norm(a[0]-b[0]) > .20 for i, a in enumerate(views) for b in views[:i]):
            return None
        corr, self.stats, self.matched, self.reference_rank = max(views, key=lambda v: v[1][0])
        self.paired_matches += 1
        return corr

    def _lateral(self, contrast, pos, rpy, C, off, yaw, station, *, wide=False):
        """Probe either side of a lost pose without resetting any watchdog.

        On a feature-poor bend the same long stripe can slide along itself.
        Require two views or a strong view with independent depth agreement.
        Use only the lateral component, never a forward step or a fix.
        """
        saved = self.stats
        tangent = np.array([cos(yaw), sin(yaw)])
        normal = np.array([-tangent[1], tangent[0]])
        views = []
        span = .95 if wide else .55
        for offset in (-span, span):
            trial = pos + offset*normal
            distances, indices = self.tree.query([*trial, *(3.*tangent)], k=4)
            for distance, index in zip(distances, indices):
                if self._out_of_time():
                    self.stats, self.matched = saved, None
                    return None
                if (distance > 3.8 or index >= len(self.v)
                        or cos(yaw-self.v[index, 3]) < .95
                        or abs(self.v[index, 4]-station) > 4.5):
                    continue
                corr = self._solve(contrast, trial, rpy, C, off, yaw, int(index),
                                   contrast="patch" if wide else True, bidirectional=True)
                if corr is None or self.stats[0] < 12:
                    continue
                across = float(corr @ normal)
                if abs(across) > .32 or abs(offset+across) < .25:
                    continue
                views.append((offset+across, self.stats, depth_support(self.depth, self.matched)))
        self.stats, self.matched = saved, None
        if self._out_of_time() or not views or np.ptp([v[0] for v in views]) > .15:
            return None
        if (np.ptp([v[1][3] for v in views]) < .50 and
                (wide or not any(v[1][0] >= 24 and v[2] for v in views))):
            return None
        shift = normal*float(np.median([v[0] for v in views]))
        best = max(views, key=lambda v: v[1][0])[1]
        self.stats = (best[0], round(float(shift[0]), 4), round(float(shift[1]), 4), best[3])
        self.lateral_steps += 1
        return shift

    def _recover(self, gray, pos, rpy, C, off, yaw, station, *, retry=None):
        """Check longitudinal alternatives on the same local stretch of road."""
        forward = np.array([cos(yaw), sin(yaw)])
        original = self.stats
        candidates = []
        # The normal solve accepts 0.95 m. Sample at slightly less than twice
        # that span to give overlapping regions without weakening the test.
        for offset in (-3.6, -1.8, 1.8, 3.6):
            trial = pos + offset*forward
            d, indices = self.tree.query([*trial, *(3*forward)], k=3)
            support = []
            for distance, index in zip(d, indices):
                if self._out_of_time():
                    self.stats, self.matched = original, None
                    return None
                if distance > 2.5 or abs(self.v[index, 4]-station) > 4.5:
                    continue
                if cos(yaw-self.v[index, 3]) < .95:
                    continue
                residual = self._solve(gray, trial, rpy, C, off, yaw, int(index))
                if retry is not None and (residual is None or self.stats[0] < 24):
                    if self._out_of_time():
                        self.stats, self.matched = original, None
                        return None
                    residual = self._solve(retry, trial, rpy, C, off, yaw, int(index),
                                           contrast=True)
                if residual is None or self.stats[0] < 24:
                    continue
                if abs(residual @ [-forward[1], forward[0]]) > .18:
                    continue
                along = float(offset + residual @ forward)
                if not .95 < abs(along) <= 4.5:
                    continue
                for road_s, other in support:
                    if abs(road_s-self.v[index, 4]) >= .5 and abs(along-other) <= .25:
                        candidates.append(.5*(along+other))
                support.append((self.v[index, 4], along))
        self.matched = None
        self.stats = original
        if not candidates or np.ptp(candidates) > .25:
            return None
        # No lateral correction. The driver bounds each step and keeps
        # the loss timer running until a normal match succeeds again.
        return forward * float(np.median(candidates))

    def _solve(self, gray, pos, rpy, C, off, yaw, i, *, contrast=False, bidirectional=False):
        ref = self.v[i]
        im, kp, xyz = self.reference(int(i))
        if contrast == "patch":
            im = self.normalized_reference(int(i))
        elif contrast:
            im = self.contrast_reference(int(i))
        diff = pos - ref[1:3]
        dz = -np.dot(diff, [cos(yaw), sin(yaw)]) * np.sin(rpy[1])
        coord = (xyz - off - np.r_[diff, dz]) @ C
        hint = coord[:, :2] / coord[:, 2, None] * 320.0 + [320, 240]
        use = (
            (coord[:, 2] > 2.25)
            & (abs(hint[:, 0] - 320) < 309)
            & (hint[:, 1] > 12)
            & (hint[:, 1] < 450)
        )
        orig = np.ascontiguousarray(kp[use, :2], np.float32)
        pred = np.ascontiguousarray(hint[use], np.float32)
        if len(orig) < 9:
            return None
        uv, ok, err = cv2.calcOpticalFlowPyrLK(
            im,
            gray,
            orig,
            pred.copy(),
            winSize=(19, 19),
            maxLevel=2,
            flags=cv2.OPTFLOW_USE_INITIAL_FLOW,
        )
        valid = (
            (ok[:, 0] == 1)
            & (err[:, 0] < 20)
            & (np.linalg.norm(uv - pred, axis=1) < 60)
        )
        if self.depth is not None and valid.any():
            hidden = foreground(self.depth, uv[valid], coord[use, 2][valid])
            self.excluded = max(self.excluded, int(hidden.sum()))
            valid[valid] = ~hidden
        if valid.sum() < 8:
            return None
        minimum = 16 if contrast and not bidirectional else 8
        if contrast:
            valid[valid] = corresponding_patches(im, gray, orig[valid], uv[valid])
            if valid.sum() < minimum:
                return None
        if bidirectional:
            # A single sparse set cannot grant a fix. Verify the backward
            # track here and require independent map-view agreement in _pair.
            back, ok, _ = cv2.calcOpticalFlowPyrLK(
                gray, im, uv[valid], orig[valid].copy(), winSize=(19, 19), maxLevel=2,
                flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
            valid[valid] = (ok[:, 0] == 1) & (np.linalg.norm(back-orig[valid], axis=1) <= 1.)
            if valid.sum() < minimum:
                return None
        uv = uv[valid]
        rays = (uv - [320.0, 240.0]) / 320.0
        local = coord[use][valid]
        mat = C[:, :2].T[None, :, :] - rays[:, :, None] * C[:, 2]
        rhs = local[:, :2] - rays * local[:, 2, None]
        # Robust solve in metres. Suppress occlusions and mismatches across depth edges.
        scale = 0.055 + 0.0025 * local[:, 2]
        corr = np.zeros(3)
        for k in range(5):
            e = np.linalg.norm(rhs - mat @ corr, axis=1) / scale
            w = np.square(1.0 / (1 + (e / (4.0 if k == 0 else 1.8)) ** 2)) / scale**2
            normal = np.einsum("ijk,ijl,i->kl", mat, mat, w)
            corr = np.linalg.solve(
                normal + np.diag([0.7, 0.7, 10.0]),
                np.einsum("ijk,ij,i->k", mat, rhs, w),
            )
        err = np.linalg.norm(rhs - mat @ corr, axis=1)
        accept = err < 1.8 * scale
        self.stats = (
            int(accept.sum()),
            round(float(corr[0]), 4),
            round(float(corr[1]), 4),
            float(ref[4]),
        )
        if (
            accept.sum() < minimum
            or accept.mean() < (.5 if contrast else .34)
            or (bidirectional and np.ptp(uv[accept, 0]) < 90.)
            or np.linalg.norm(corr[:2]) > 0.95
            or abs(corr[2]) > 0.38
        ):
            return None
        # Retain the observed inlier rays with their reference-map depth for
        # display. No live depth, predicted pixels or rejected pairs are drawn.
        z = local[accept, 2] - corr @ C[:, 2]
        self.matched = np.column_stack((rays[accept], np.ones(len(z)))) * z[:, None]
        return corr[:2]


def lamp(rgb):
    crop = rgb[:202, 126:514]
    hsv = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV)
    h, s, v = cv2.split(hsv)
    mask = (
        (s > 112) & (v > 164) & ((h <= 35) | (h >= 168) | ((h >= 43) & (h <= 95)))
    ).astype("uint8")
    cand = []
    for x, y, w, t, n in cv2.connectedComponentsWithStats(mask)[2][1:]:
        if (
            n < 12
            or w > 35
            or t > 35
            or w / t < 0.55
            or w / t > 1.7
            or n < 0.43 * w * t
        ):
            continue
        c = np.median(h[y : y + t, x : x + w][mask[y : y + t, x : x + w] > 0])
        label = "green" if 43 <= c <= 95 else ("yellow" if 12 <= c <= 35 else "red")
        cx = x + w / 2 - 1.43 * w * ({"green": 1, "yellow": 0, "red": -1}[label])
        if not 2 * w < cx < 388 - 2 * w:
            continue
        housing = v[y : y + t, int(cx - 2 * w) : int(cx + 2 * w)]
        if housing.size == 0 or np.median(housing) > 97:
            continue
        cand.append((n / (1 + abs(cx - 194) / 85), label, cx + 126, y, w))
    return max(cand, default=(0, "unknown", 0, 0, 0))
