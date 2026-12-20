"""Roadside RGB-D vehicles and class-independent crossings on the WS5 depth grid."""
import cv2
import numpy as np

from patrol_limits import GRID_TIMEOUT_S, SHOULDER_LOOKAHEAD_M

MIN_CLUSTER_CELLS = 2


def cone_returns(rgb, depth, camera, plane):
    """Locate low orange returns relative to the fitted road on a bend or hill."""
    # Include the shaded base. Require several narrow vertical returns separated
    # in depth so a red road, a car or a single orange pedestrian cannot qualify.
    top = 140
    hsv = cv2.cvtColor(rgb[top:400], cv2.COLOR_RGB2HSV)
    v, u = np.nonzero(cv2.inRange(hsv, (5, 95, 40), (23, 255, 255)))
    v += top
    z = depth[v, u]
    c, s = np.cos(camera.pitch_rad), np.sin(camera.pitch_rad)
    up = (camera.cy-v)*z/camera.fy
    x = camera.camera_x_m + c*z + s*up
    y = (camera.cx-u)*z/camera.fx
    h = camera.height_m - s*z + c*up - (plane[0]*x + plane[1]*y + plane[2])
    radius = np.hypot(x, y)
    valid = (z > .35) & (x > 2.) & (radius < 26.) & (h > -.25) & (h < 1.25)
    if valid.sum() < 18:
        return ()
    x, y, h = x[valid], y[valid], h[valid]
    radius = radius[valid]
    order = np.argsort(radius)
    points = []
    for ids in np.split(order, np.flatnonzero(np.diff(radius[order]) > .45)+1):
        if len(ids) < 6:
            continue
        low, high = np.percentile(np.column_stack((x[ids], y[ids], h[ids])), [5, 95], axis=0)
        dx, dy, dz = high-low
        if dx <= .65 and .08 <= dy <= .70 and .16 <= dz <= 1. and high[2] >= .18:
            points.append((float(np.median(x[ids])), float(np.median(y[ids]))))
    return points if len(points) >= 3 else ()


def cone_row(points):
    """Measure spacing in route coordinates, not relative to the current heading."""
    points = sorted((s, y) for s, y in points if abs(y) <= 3.)
    for i, a in enumerate(points):
        row = [a]
        for b in points[i+1:]:
            dx, dy = b[0]-row[-1][0], b[1]-row[-1][1]
            if (1.45 <= dx <= 2.55 and .12 <= abs(dy) <= 1.05
                    and (len(row) == 1 or dy*(row[-1][1]-a[1]) > 0.)):
                row.append(b)
        if len(row) >= 3 and any(abs(y) <= 1.05 for _, y in row):
            return row
    return ()


class ConeApproach:
    """Confirm the same row on successive grids and target its nearest cone."""
    def __init__(self):
        self.last = None
        self.previous = self.confirmed = ()

    def update(self, t, points, world, rot, route, index):
        if self.last is not None and (t <= self.last or t-self.last > GRID_TIMEOUT_S):
            self.previous = self.confirmed = ()
            self.last = None
        if not points:
            # Keep the stop target only briefly. Never infer free space here.
            return self.confirmed
        segment = route[index:index+270:2]
        axis = np.column_stack((np.cos(segment[:, 3]), np.sin(segment[:, 3])))
        bumper = segment[:, 1:3] + 3.30*axis
        current = []
        for point in world + np.asarray(points) @ rot:
            k = int(np.argmin(np.sum((point-bumper)**2, axis=1)))
            delta = point-bumper[k]
            current.append((float(segment[k, 0]+delta @ axis[k]),
                            float(delta @ [-axis[k, 1], axis[k, 0]])))
        current = cone_row(current)
        if not current:
            return self.confirmed
        matches = sum(any(abs(a-x) < .55 and abs(b-y) < .40 for x, y in self.previous)
                      for a, b in current)
        self.last, self.previous = t, current
        if matches >= 2:
            self.confirmed = current
        else:
            self.confirmed = ()
        return self.confirmed


def sedan_returns(rgb, depth, camera):
    """Near faces of AvSim's orange-red cars in the front exposure, in body metres."""
    # Include the shaded paint and grey glass of backlit cars. Flat red asphalt
    # cannot supply a vertical face at a common depth. The bottom is our hood.
    top = 150
    hsv = cv2.cvtColor(rgb[top:435], cv2.COLOR_RGB2HSV)
    paint = cv2.inRange(hsv, (0, 68, 32), (16, 255, 255))
    paint |= cv2.inRange(hsv, (170, 68, 32), (179, 255, 255))
    mask = cv2.morphologyEx(paint, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    points = []
    c, s = np.cos(camera.pitch_rad), np.sin(camera.pitch_rad)
    for label, (x, y, w, h, area) in enumerate(stats[1:], 1):
        if not (13 <= w <= 360 and 8 <= h <= 200 and .70 <= w/h <= 3.6
                and .23*w*h <= area <= .96*w*h):
            continue
        roi = np.s_[y:y+h, x:x+w]
        v, u = np.nonzero((labels[roi] == label) & (paint[roi] != 0))
        v, u = v+y+top, u+x
        z = depth[v, u]
        valid = (z > 1.) & (z < SHOULDER_LOOKAHEAD_M+4.)
        if valid.sum() < 36:
            continue
        face = np.percentile(z[valid], 15)
        near = valid & (abs(z-face) <= .85)
        if near.sum() < 32:
            continue
        # Check for a window on the car itself, not sky above an orange object.
        glass = np.s_[y+h//12:y+2*h//3, x+w//10:x+9*w//10]
        glass_depth = depth[top:435][glass]
        window = hsv[glass]
        if ((window[:, :, 1] < 80) & (window[:, :, 2] >= 42)
                & (abs(glass_depth-face) <= 1.6)).mean() < .05:
            continue
        # The roof and glass recede from the trunk. Measure height across
        # this depth range, but anchor motion at the near face, not the roof.
        body = near | (valid & (z >= face) & (z-face <= 1.85))
        up = (camera.cy-v[body])*z[body]/camera.fy
        height = camera.height_m - s*z[body] + c*up
        low, high = np.percentile(height, [3, 97])
        left = (camera.cx-u[near])*z[near]/camera.fx
        ahead = camera.camera_x_m + c*z[near] + s*(camera.cy-v[near])*z[near]/camera.fy
        a, b = np.percentile(left, [3, 97])
        if 1.0 <= b-a <= 2.65 and .38 <= high-low <= 1.65 and .50 < high < 2.45:
            points.append((float(np.median(ahead)), float((a+b)/2)))
    return points


class ShoulderTracker:
    """Project the same near face onto the route at each camera pose, including bends."""
    def __init__(self):
        self.tracks = []
        self.last = None
        self.candidates = []

    def update(self, stamp, points, world, rot, route, index):
        if self.last is not None and stamp <= self.last:
            return None
        if self.last is None or stamp-self.last > GRID_TIMEOUT_S:
            self.tracks.clear()
        self.last = stamp
        self.candidates = []
        if not points:
            self.tracks.clear()
            return None
        start = route[index, 0]
        end = np.searchsorted(route[:, 0], start+SHOULDER_LOOKAHEAD_M+1.)
        segment = route[index:end:2]
        axis = np.column_stack((np.cos(segment[:, 3]), np.sin(segment[:, 3])))
        bumper = segment[:, 1:3] + 3.30*axis  # rear axle to front bumper
        for point in world + np.asarray(points) @ rot:
            k = int(np.argmin(np.sum((point-bumper)**2, axis=1)))
            delta = point-bumper[k]
            station = float(segment[k, 0]+delta @ axis[k])
            side = float(delta @ [-axis[k, 1], axis[k, 0]])
            if 0 < station-start <= SHOULDER_LOOKAHEAD_M and 1.45 <= abs(side) <= 4.3:
                self.candidates.append((station, side))
        # One-to-one in the compensated frame. A single view or a vehicle
        # travelling down the shoulder is not evidence of a parked car.
        tracks = [[] for _ in self.candidates]
        pairs = []
        for i, track in enumerate(self.tracks):
            t, a, b = track[-1]
            for j, (p, q) in enumerate(self.candidates):
                distance = np.hypot(p-a, q-b)
                if distance <= .35 + .6*(stamp-t):
                    pairs.append((distance, i, j))
        used = set()
        for _, i, j in sorted(pairs):
            if i not in used and not tracks[j]:
                tracks[j] = self.tracks[i][-2:]
                used.add(i)
        self.tracks = tracks
        parked = []
        for track, (p, q) in zip(tracks, self.candidates):
            track.append((stamp, p, q))
            t, a, b = track[0]
            if (len(track) == 3 and stamp-t >= .18 and
                    np.hypot(p-a, q-b) <= .14 + .45*(stamp-t)):
                parked.append(p)
        return max(parked, default=None)


def track_velocity(track):
    """Constant velocity Kalman filter on station and lateral position.

    Equal independent axis noise allows one shared 2x2 covariance. Replaying
    the last 0.65 s also bounds the memory of an association or direction error.
    """
    t, s, y, _ = track[0]
    te, se, ye, _ = track[-1]
    vx, vy = (se-s)/(te-t), (ye-y)/(te-t)
    # Per-axis 0.10 m measurement sigma on a 0.20 m grid.
    r = .10**2
    p, cov, v = r, 0., 2.**2
    for stamp, a, b, _ in track[1:]:
        dt, t = stamp-t, stamp
        s, y = s+dt*vx, y+dt*vy
        q = (2.*dt)**2
        p += 2.*dt*cov + dt*dt*(v + .25*q)
        cov += dt*(v + .5*q)
        v += q
        k, kv = p/(p+r), cov/(p+r)
        vx, vy = vx+kv*(a-s), vy+kv*(b-y)
        s, y = s+k*(a-s), y+k*(b-y)
        p, cov, v = (1.-k)*p, (1.-k)*cov, v-kv*cov
    return vx, vy


class CrossingTracker:
    """Project compact returns into the local lane and check for motion into it."""
    def __init__(self):
        self.tracks = []
        self.last = None
        self.until = 0.
        self.conflict_s = None
        self.unconfirmed = 0
        self.rejected = ""
        self.gap_history = self.pending_pair = None
        self.joined = False
        self.incoming = self.protected = None
        self.entry_side = 0.
        self.seen_middle = self.exit_confirmed = False

    def protect(self, stamp, station, risk, first):
        """Keep the forecast active until the object can clear the entire corridor.

        Braking reduces our own speed and can end a TTC conflict before the
        pedestrian has even entered the road. A blank strip then is not clearance.
        """
        self.exit_confirmed = False
        if risk is not None and (first is None or risk[0] <= first+1.):
            distance, lateral, vy, _ = risk
            if self.conflict_s is None or stamp >= self.until:
                self.protected = self.incoming
                self.entry_side = np.sign(lateral)
                self.seen_middle = False
            elif self.incoming is not self.protected:
                # Multiple or interrupted tracks must retain the full time bound.
                self.protected = None
            self.until = max(self.until, stamp + (abs(lateral)+1.25)/abs(vy))
            self.conflict_s = station + distance
        track = self.protected
        if track and track[-1][0] == stamp and stamp < self.until:
            _, s, y, edge = track[-1]
            if abs(s - self.conflict_s) > 1.:
                self.protected = None
            elif first is not None and abs(station + first - s) < 1. and abs(y) <= .875:
                self.seen_middle = True
            elif (self.seen_middle and first is None and risk is None and len(track) >= 2
                  and all(p[3]*self.entry_side < -1.25 for p in track[-2:])
                  and (edge-track[-2][3])*self.entry_side <= 0.):
                # The actual trailing edge passed the opposite side. The map
                # still has to show clear ground on consecutive new frames.
                self.exit_confirmed = True
                self.until = stamp
        if self.conflict_s is None or stamp >= self.until:
            self.conflict_s = None
            self.protected = None
            return None
        return max(0., self.conflict_s-station)

    @staticmethod
    def _reentry(before, after, stamp, point, edge):
        """Require a continuous inward displacement, not a predicted position.

        If movement was already visible before the gap, a new return has to
        agree with its direction and timing. Otherwise wait for TWO new
        returns and require actual entry into the corridor. All values are
        measurements from the grid. There are no interpolated track points.
        """
        if len(after) > 1:
            return None
        s, y = point
        t0, s0, y0, e0 = before[0]
        t1, s1, y1, e1 = before[-1]
        side, age = np.sign(y0), stamp-t0
        t2, s2, y2, e2 = after[0] if after else (stamp, s, y, edge)
        if not (.29 <= age <= .65 and 0. < t2-t1 <= .45
                and 1.25 < abs(y0) <= 3.8 and 0. < side*y <= 2.3
                and .12 <= (y1-y2)*side <= .20+3.5*(t2-t1)
                and .12 <= (e1-e2)*side
                and .39 <= (y0-y)*side <= .20+3.5*age
                and .39 <= (e0-edge)*side):
            return None
        if after:
            if not (0. < stamp-t2 <= .20 and 1.25 < side*y2 <= 1.85
                    and side*y <= 1.25 and .12 <= (y2-y)*side
                    and .12 <= (e2-edge)*side):
                return None
        elif (y0-y1)*side < .12 or (e0-e1)*side < .12:
            return None
        history = before + after
        stations = [s]
        widths = [side*(y-edge)]
        for t, a, b, e in history:
            # Lateral centre and nearest edge must independently follow
            # the same time course to within less than one 20 cm cell.
            f = (t-t0)/age
            if max(abs(b-(y0+(y-y0)*f)), abs(e-(e0+(edge-e0)*f))) > .15+1e-8:
                return None
            stations.append(a)
            widths.append(side*(b-e))
        if (max(stations)-min(stations) > .35 or min(widths) < .05
                or max(widths) > .4 or max(widths)-min(widths) > .12):
            return None
        return history

    def _bridge(self, stamp, points, edges):
        """A gap can inform a new threat, never an empty grid or an early exit."""
        candidate, self.gap_history = self.gap_history, None
        pending, self.pending_pair = self.pending_pair, None
        just_joined, self.joined = self.joined, False
        if len(points) == 0:
            if not just_joined and len(self.tracks) == 1 and len(self.tracks[0]) >= 2:
                last = self.tracks[0]
                prior = last[-3:] if len(last) >= 3 and last[-2][0]-last[-3][0] <= .20 else last[-2:]
                if prior[-1][0]-prior[-2][0] <= .20:
                    self.gap_history = (1, prior)
            elif not self.tracks and candidate and candidate[0] == 1:
                self.gap_history = (2, candidate[1])
            return None
        if len(points) != 1 or edges is None:
            return None
        if pending and len(self.tracks) == 1:
            history = self._reentry(pending, self.tracks[0], stamp, points[0], edges[0])
            self.joined = history is not None
            return history
        if self.tracks or not candidate:
            return None
        blanks, candidate = candidate
        history = self._reentry(candidate, [], stamp, points[0], edges[0])
        if history:
            self.joined = True
            return history
        self.pending_pair = candidate[-2:]
        candidate = self.pending_pair
        if blanks > 1:
            return None
        (t0, s0, y0, edge0), (t1, s1, y1, edge1) = candidate
        s, y = points[0]
        edge = edges[0]
        side = np.sign(y0)
        if not (0. < t1-t0 <= .20 and .19 <= stamp-t0 <= .40
                and 0. < stamp-t1 <= .30 and 1.25 < abs(y0) <= 2.6
                and 1.25 < side*y1 <= abs(y0)+.05 and 0. < side*y <= 1.25
                and max(abs(s-s1), abs(s-s0), abs(s0-s1)) <= .35
                and .24 <= (y0-y)*side <= .20+3.5*(stamp-t0)
                and .24 <= (edge0-edge)*side
                and 0. < (edge1-edge)*side
                and abs((y-edge)-(y1-edge1)) <= .16):
            return None
        self.pending_pair = None
        self.joined = True
        return candidate

    def update(self, stamp, points, station, speed, edges=None):
        """Track centroid motion and the signed lateral position of its inboard edge."""
        self.unconfirmed = 0
        self.incoming = None
        threats = 0
        rejected = {}
        if self.last is not None and (stamp <= self.last or stamp-self.last > .4):
            self.tracks.clear()
            self.gap_history = self.pending_pair = None
        history = self._bridge(stamp, points, edges)
        self.last = stamp
        old = self.tracks
        self.tracks = []
        matches = []
        for i, track in enumerate(old):
            t, x, y, _ = track[-1]
            vx, vy = track_velocity(track) if len(track) >= 3 else (0., 0.)
            dt = stamp-t
            for j, (a, b) in enumerate(points):
                distance = np.hypot(a-x, b-y)
                if distance <= .35 + 4.*(stamp-t):
                    predicted = np.hypot(a-x-vx*dt, b-y-vy*dt)
                    matches.append((.35*distance+.65*predicted, i, j))
        used, paired = set(), {0: history} if history else {}
        for _, i, j in sorted(matches):
            if i not in used and j not in paired:
                used.add(i)
                paired[j] = old[i]
        conflict = None
        for j, (s, y) in enumerate(points):
            # Retain the list identity only while matched on consecutive grids.
            track = paired.get(j, [])
            track[:] = [pt for pt in track if stamp-pt[0] <= .65]
            edge = y if edges is None else edges[j]
            track.append((stamp, s, y, edge))
            self.tracks.append(track)
            t0, s0, y0, edge0 = track[0]
            dt = stamp-t0
            if len(track) < 3 or dt < .19 or abs(y-y0) < .24:
                rejected["history"] = rejected.get("history", 0)+1
                continue
            vx, vy = track_velocity(track)
            distance = s-station
            if not (0. < distance <= 15 and .55 < abs(vy) < 5. and abs(vx) < 2.5):
                rejected["range_or_speed"] = rejected.get("range_or_speed", 0)+1
                continue
            # A fragmented return already inside the corridor (e.g. a stopped
            # vehicle) is a direct range check, not evidence of lateral entry.
            if abs(y0) <= 1.25 and abs(y) <= 1.25:
                rejected["within_path"] = rejected.get("within_path", 0)+1
                continue
            # At the roadside, a track mostly travelling along the road is
            # not a reliable crossing forecast. Direct footprint hits still win.
            if y*vy >= 0 or abs(y) > 4.3 or (abs(y) > 2. and abs(vx) > abs(vy)):
                rejected["direction"] = rejected.get("direction", 0)+1
                continue
            # Look for an intersection of the predicted lateral movement with
            # the body corridor before the vehicle clears the object's station.
            enter = max(0., (abs(y)-1.25)/abs(vy))
            leave = (abs(y)+1.25)/abs(vy)
            approach = max(2., speed-vx)
            if enter > min(2.3, (distance+4.1)/approach) or leave < distance/approach-.3:
                rejected["time"] = rejected.get("time", 0)+1
                continue
            # A partially visible object can shrink toward the road even
            # when its road-facing edge never moves. Check both displacements.
            if (edge-edge0)*np.sign(vy) < .24:
                rejected["edge"] = rejected.get("edge", 0)+1
                self.unconfirmed += 1
                continue
            event = (distance, float(y), float(vy), distance/approach)
            threats += 1
            self.incoming = track if threats == 1 else None
            if conflict is None or distance < conflict[0]:
                conflict = event
        self.rejected = "|".join(f"{k}={v}" for k, v in sorted(rejected.items()))
        return conflict

    def detect(self, stamp, cells, cell, origin, world, rot, route, index, speed):
        _, labels, stats, centres = cv2.connectedComponentsWithStats((cells == 100).astype(np.uint8))
        compact = ((stats[1:, 4] >= MIN_CLUSTER_CELLS) & (stats[1:, 4] <= 38) &
                   (stats[1:, 2] <= 8) & (stats[1:, 3] <= 8))
        ids = np.flatnonzero(compact)+1
        xy = origin + (centres[ids]+.5)*cell
        keep = (xy[:, 0] > 1.9) & (abs(xy[:, 1]) < 8.)
        segment = route[index:index+161:2]
        direction = np.column_stack((np.cos(segment[:, 3]), np.sin(segment[:, 3])))
        front = segment[:, 1:3] + 3.30 * direction
        projected, edges = [], []
        for label, p in zip(ids[keep], world + xy[keep] @ rot):
            k = np.argmin(np.sum((p-front)**2, axis=1))
            u = direction[k]
            delta = p-front[k]
            normal = np.array([-u[1], u[0]])
            lateral = delta @ normal
            if abs(lateral) <= 5.0:
                # Project the actual occupied cell centres, not the corners of
                # their bounding box. Limit the search to the component's ROI.
                x, y, w, h = stats[label, :4]
                rows, cols = np.nonzero(labels[y:y+h, x:x+w] == label)
                offsets = (np.column_stack((cols+x, rows+y))-centres[label])*cell
                values = lateral + offsets @ (rot @ normal)
                edges.append(float(values.min() if lateral > 0 else values.max()))
                projected.append((float(segment[k, 0]+delta @ u), float(lateral)))
        return self.update(stamp, projected, route[index, 0], speed, edges)
