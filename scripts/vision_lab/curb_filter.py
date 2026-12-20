"""Camera-only curb contact lines and clearance of the four swept tires."""

import cv2
import numpy as np


class CurbFilter:
    def __init__(self, xs, ys, car, *, minimum_gap=None, bend_allowance=None, exact_tire_gap=False):
        self.car = car
        self.minimum_gap = car.minimum_margin_m if minimum_gap is None else minimum_gap
        self.bend_allowance = car.curb_tracking_allowance_m if bend_allowance is None else bend_allowance
        self.x0, self.y0 = float(xs[0]), float(ys[0])
        self.dx, self.dy = float(xs[1]-xs[0]), float(ys[0]-ys[1])
        self.contact = self.obstacle = self.distance = None
        self.exact_tire_gap = exact_tire_gap
        self._tire_raster = None

    def update(self, pavement, seen, hsv, image_edges, *, defer_distance=False):
        # A curb has a contact edge on the road and stone or a sidewalk outside
        # it. A painted stripe has pavement on both sides. Grass alone is dark
        # or green and lacks the broad, low-chroma concrete support.
        hue, sat, value = cv2.split(hsv)
        blue, green, red = (v.astype(np.int16) for v in cv2.split(cv2.cvtColor(hsv,cv2.COLOR_HSV2BGR)))
        # The dark vertical face can share asphalt's blue-to-red ratio. Its
        # green channel separates the road-side foot of the curb from the cap.
        face = (green > blue+3) & (green > red+3) & (sat > 24)
        self.pavement,self.seen = pavement,seen
        pavement = pavement & ~face
        self.junction_pavement = pavement
        stone = (sat < 96) & (value > 38) & ((hue < 43) | (sat < 45))
        outside = (stone & ~pavement & seen).astype(np.uint8)
        broad = cv2.morphologyEx(outside,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
        beside_stone = cv2.dilate(broad,np.ones((5,11),np.uint8)).astype(bool)
        visible = cv2.erode(seen.astype(np.uint8),np.ones((3,5),np.uint8)).astype(bool)
        rim = pavement & ~cv2.erode(pavement.astype(np.uint8),np.ones((3,3),np.uint8)).astype(bool)
        contrast = cv2.dilate(image_edges,np.ones((3,7),np.uint8)).astype(bool)
        contacts = (rim & visible & beside_stone & contrast).astype(np.uint8)
        # Select extended contours in the ground plane, including a far edge
        # running across the image on a tight bend.
        joined = cv2.dilate(contacts,np.ones((3,5),np.uint8))
        _,labels,stats,_ = cv2.connectedComponentsWithStats(joined,connectivity=8)
        keep = np.maximum((stats[:,cv2.CC_STAT_HEIGHT]-2)*self.dx,
                          (stats[:,cv2.CC_STAT_WIDTH]-4)*self.dy) >= .85
        keep[0] = False
        self.contact = contacts.astype(bool) & keep[labels]
        adjacent = cv2.dilate(self.contact.astype(np.uint8),np.ones((13,33),np.uint8)).astype(bool)
        sidewalk = adjacent & seen & ~pavement & (stone | face)
        # Resample the 20 x 8 cm ground cells onto a square grid for distances.
        self.obstacle = self.contact | sidewalk
        if defer_distance:
            self.distance = self._tire_raster = None
        else:
            self.set_obstacles(self.obstacle)
        return [self.contact & ~np.roll(pavement,sign,axis=1) for sign in (1,-1)]

    def set_obstacles(self, mask):
        h, w = mask.shape
        square = cv2.resize(mask.astype(np.uint8), (w, round(h*self.dx/self.dy)), interpolation=cv2.INTER_NEAREST)
        self.distance = cv2.distanceTransform(1-square, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)*self.dy
        self._tire_raster = None
        if self.exact_tire_gap:
            # Keep the original cells. The resized square distance image alone loses
            # the longitudinal footprint of an anisotropic input pixel.
            occupied = np.asarray(mask, dtype=bool).copy()
            distance = self.distance
            if not np.isclose(self.dx, self.dy, rtol=1.e-6):
                from scipy.ndimage import distance_transform_edt
                distance = distance_transform_edt(~occupied, sampling=(self.dx, self.dy))
            occupied.setflags(write=False)
            self._tire_raster = occupied, distance, bool(np.any(occupied))

    def _distances(self, xy):
        col = (self.y0-xy[...,1])/self.dy
        row = (xy[...,0]-self.x0+self.dx/2)/self.dy-.5
        return cv2.remap(self.distance,col.astype(np.float32),row.astype(np.float32),
                         cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=1000.)

    def _conflict(self, path):
        """Return the arc-length interval of the first curb hit by a swept tire."""
        if self.distance is None or len(path)<2:
            return None
        car = self.car
        xy = np.asarray(path,dtype=float)
        arc = np.r_[0.,np.cumsum(np.linalg.norm(np.diff(xy,axis=0),axis=1))]
        length = min(arc[-1],20.)
        if length < .25:
            return None
        samples = np.linspace(0.,length,int(np.ceil(length/.16))+1)

        def positions(s):
            return np.column_stack((np.interp(s,arc,xy[:,0]),np.interp(s,arc,xy[:,1])))

        centers = positions(samples)
        tangent = positions(samples+.55)-positions(samples-.55)
        heading = np.unwrap(np.arctan2(tangent[:,1],tangent[:,0]))
        k = np.clip(np.gradient(heading,samples),-np.tan(car.steering_limit_rad)/car.wheelbase_m,
                    np.tan(car.steering_limit_rad)/car.wheelbase_m)
        # base_link is forward of the rear axle. Its velocity is tilted
        # toward the inside of a turn relative to the chassis heading.
        yaw = heading-np.arctan(car.rear_axle_offset_m*k)
        clear = self._wheel_gaps(centers[None,:,:],yaw[None,:],k[None,:])[0] >= self.minimum_gap
        hit = np.flatnonzero(~clear)
        if not len(hit):
            return None
        gaps = np.flatnonzero(np.diff(samples[hit])>.8)
        last = hit[gaps[0]] if len(gaps) else hit[-1]
        return samples[hit[0]],samples[last]

    def _prefix(self, path, conflict, speed):
        if conflict is None:
            return path
        end = conflict[0]-.45
        if end < max(self.car.wheelbase_m+self.car.wheel_radius_m,.5+abs(speed)**2/2.):
            return ()
        xy = np.asarray(path)
        arc = np.r_[0.,np.cumsum(np.linalg.norm(np.diff(xy,axis=0),axis=1))]
        point = [np.interp(end,arc,xy[:,i]) for i in (0,1)]
        return tuple(map(tuple,np.vstack((xy[arc<end],point))))

    def limit_path(self, path, speed):
        return self._prefix(path,self._conflict(path),speed)

    def safe_path(self, path, speed, lane):
        """Look for a drivable lateral correction before accepting a shorter path."""
        conflict = self._conflict(path)
        if conflict is None:
            return path
        best = self._prefix(path,conflict,speed)
        xy = np.asarray(path)
        arc = np.r_[0.,np.cumsum(np.linalg.norm(np.diff(xy,axis=0),axis=1))]
        if arc[-1]<3:
            return best
        # Roll out two consecutive steering commands from the current rear axle.
        # This allows an early turn away and a countersteer back into the exit.
        horizon = min(11.,float(arc[-1]))
        samples = np.linspace(0.,horizon,int(np.ceil(horizon/.18))+1)
        ds = samples[1]
        positions,yaw,curvature = self._steering_paths(samples)
        reference = np.column_stack([np.interp(samples,arc,xy[:,i]) for i in (0,1)])
        tangent = np.gradient(reference,axis=0)
        target_yaw = np.arctan2(tangent[:,1],tangent[:,0])
        difference = np.linalg.norm(positions-reference,axis=2)
        wheel_gap = self._wheel_gaps(positions,yaw,curvature)
        clear = wheel_gap>=self.minimum_gap
        rows = np.rint((positions[...,0]-self.x0)/self.dx).astype(int)
        cols = np.rint((self.y0-positions[...,1])/self.dy).astype(int)
        within = (rows>=0)&(rows<self.seen.shape[0])&(cols>=0)&(cols<self.seen.shape[1])
        rows,cols = rows.clip(0,self.seen.shape[0]-1),cols.clip(0,self.seen.shape[1]-1)
        visible = within & self.seen[rows,cols]
        clear &= (~visible | self.pavement[rows,cols]) & (difference<2.)
        clear &= self._inside_paint(positions,reference,lane)
        # Each decision is based on the entire prefix. An unobstructed stretch
        # beyond a collision cannot make that candidate usable again.
        prefix = np.logical_and.accumulate(clear,axis=1)
        count = prefix.sum(axis=1)
        last = np.where(count==len(samples),count-1,np.maximum(0,count-1-int(np.ceil(.45/ds))))
        indices = np.arange(len(last))
        length = samples[last]
        aligned = np.cos(yaw[indices,last]-target_yaw[last])
        shortfall = np.maximum(0.,self.car.boundary_margin_m-wheel_gap)
        margin_cost = np.max(np.where(np.arange(len(samples))<=last[:,None],shortfall,0.),axis=1)
        cost = (2.8*(horizon-length) + 1.35*difference[indices,last]**2 + 1.5*(1.-aligned) + 7.*margin_cost
                + (difference**2*prefix).sum(axis=1)/np.maximum(1,count) + 1.5*abs(curvature[:,0]))
        best_length = float(np.linalg.norm(np.diff(best,axis=0),axis=1).sum()) if len(best)>1 else 0.
        for idx in np.argsort(cost):
            if length[idx]<=max(best_length+.4,self.car.wheelbase_m+self.car.wheel_radius_m):
                continue
            end = last[idx]+1
            if visible[idx,:end].sum()<3:
                continue
            candidate = tuple(map(tuple,positions[idx,:end]))
            # Recheck the actual output polyline, including its terminal tangent.
            checked = self.limit_path(candidate,speed)
            if checked is candidate:
                return candidate
            if len(checked)>1:
                checked_length = np.linalg.norm(np.diff(checked,axis=0),axis=1).sum()
                if checked_length>best_length+.4 and self._conflict(checked) is None:
                    best,best_length = checked,checked_length
        return best

    def _steering_paths(self, samples):
        car = self.car
        angles = np.linspace(-car.steering_limit_rad,car.steering_limit_rad,11)
        first,second,switch = (a.reshape(-1,1) for a in np.meshgrid(angles,angles,[2.8,4.6],indexing="ij"))
        blend = np.clip((samples-switch+.5),0.,1.)
        steering = first+(second-first)*blend
        k = np.tan(steering)/car.wheelbase_m
        step = samples[1]-samples[0]
        turn = (k[:,:-1]+k[:,1:])*step/2
        yaw = np.c_[np.zeros(len(k)),np.cumsum(turn,axis=1)]
        half = yaw[:,:-1]+turn/2
        rear_x = np.c_[np.zeros(len(k)),np.cumsum(np.cos(half)*step,axis=1)]-car.rear_axle_offset_m
        rear_y = np.c_[np.zeros(len(k)),np.cumsum(np.sin(half)*step,axis=1)]
        centers = np.stack((rear_x+car.rear_axle_offset_m*np.cos(yaw),
                            rear_y+car.rear_axle_offset_m*np.sin(yaw)),axis=2)
        return centers,yaw,k

    def _wheel_gaps(self, positions, yaw, curvature):
        car = self.car
        fwd = np.stack((np.cos(yaw),np.sin(yaw)),axis=-1)
        lat = np.stack((-fwd[...,1],fwd[...,0]),axis=-1)
        gap = np.full(yaw.shape,np.inf)
        # Five disks cover the entire tire rectangle, including its corners.
        roll = np.linspace(-car.wheel_radius_m,car.wheel_radius_m,5)
        # On a bend, projection and tracking uncertainty grow as the predicted
        # chassis turns away from the current camera heading.
        bend = np.clip((np.abs(yaw)-.22)/.24,0.,1.)
        allowance = self.dy/2 + bend*np.maximum(0.,self.bend_allowance-self.dy/2)
        envelope = np.hypot(car.tire_width_m/2,(roll[1]-roll[0])/2)+allowance
        for side in (-1,1):
            steer = np.arctan2(car.wheelbase_m*curvature,1.-side*car.track_width_m*curvature/2)
            for axle,angle in ((-car.rear_axle_offset_m,yaw),(car.wheelbase_m-car.rear_axle_offset_m,yaw+steer)):
                wheel = positions+axle*fwd+side*car.track_width_m/2*lat
                axis = np.stack((np.cos(angle),np.sin(angle)),axis=-1)
                probes = wheel[...,None,:]+axis[...,None,:]*roll[:,None]
                if self.exact_tire_gap and self._tire_raster is not None:
                    wheel_gap = self._raster_wheel_gap(wheel, angle, probes, envelope, allowance-self.dy/2)
                else:
                    values = self._distances(probes.reshape(len(positions),-1,2)).reshape(*yaw.shape,len(roll))
                    wheel_gap = values.min(axis=2)-envelope
                gap = np.minimum(gap,wheel_gap)
        return gap

    def _raster_wheel_gap(self, wheel, angle, probes, envelope, bend):
        """Certify distant wheels by disks, then measure nearby tire/pixel rectangle distances."""
        mask, distance, any_pixels = self._tire_raster
        if not any_pixels:
            # The wheel gap is also serialized by the diagnostic status stream.
            return np.full(angle.shape, 1000.)
        rows = (probes[..., 0]-self.x0)/self.dx
        cols = (self.y0-probes[..., 1])/self.dy
        i = np.rint(rows).astype(np.intp).clip(0, mask.shape[0]-1)
        j = np.rint(cols).astype(np.intp).clip(0, mask.shape[1]-1)
        # Distance to occupied centres is 1-Lipschitz. Subtract the sampling
        # displacement and the full pixel circumradius before accepting any disk.
        lower = distance[i, j] - np.hypot((rows-i)*self.dx, (cols-j)*self.dy)
        pixel_radius = np.hypot(self.dx, self.dy)/2
        result = lower.min(axis=-1) - pixel_radius - (envelope-self.dy/2) - 1.e-6
        ambiguous = result <= self.minimum_gap
        if not np.any(ambiguous):
            return result
        # A probe lies on the tire's longitudinal centreline. If that point is
        # inside an occupied pixel the exact distance is already zero.
        direct = np.any(mask[i, j] & (abs(rows-i) <= .5) & (abs(cols-j) <= .5), axis=-1)
        result[direct] = -bend[direct]
        pending = np.flatnonzero(ambiguous & ~direct)
        if not len(pending):
            return result
        flat_wheel, flat_angle, flat_bend = wheel.reshape(-1, 2), angle.ravel(), bend.ravel()
        # Bound temporary arrays for both single poses and thousands of rollout poses.
        for start in range(0, len(pending), 384):
            ids = pending[start:start+384]
            result.flat[ids] = self._near_pixel_gaps(flat_wheel[ids], flat_angle[ids], flat_bend[ids])
        return result

    def _near_pixel_gaps(self, wheel, angle, bend):
        mask = self._tire_raster[0]
        length, width = self.car.wheel_radius_m, self.car.tire_width_m/2
        hx, hy = self.dx/2, self.dy/2
        # Include pixels beyond the decision threshold to retain a metric gap
        # for ranking motion. Larger distances are conservative lower bounds.
        ceiling = self.minimum_gap + bend + .10
        radius = np.hypot(length, width) + ceiling.max()
        nx, ny = int(np.ceil(radius/self.dx))+1, int(np.ceil(radius/self.dy))+1
        offsets_x, offsets_y = np.mgrid[-nx:nx+1, -ny:ny+1]
        i = np.rint((wheel[:, :1]-self.x0)/self.dx).astype(np.intp) + offsets_x.ravel()
        j = np.rint((self.y0-wheel[:, 1:])/self.dy).astype(np.intp) + offsets_y.ravel()
        inside = (i >= 0) & (i < mask.shape[0]) & (j >= 0) & (j < mask.shape[1])
        p, q = np.nonzero(inside & mask[i.clip(0, mask.shape[0]-1), j.clip(0, mask.shape[1]-1)])
        best = ceiling.copy()
        if len(p):
            x = self.x0 + self.dx*i[p, q] - wheel[p, 0]
            y = self.y0 - self.dy*j[p, q] - wheel[p, 1]
            c, s = np.cos(angle[p]), np.sin(angle[p])
            along, across = x*c + y*s, y*c - x*s
            longitudinal = abs(along) - length - hx*abs(c) - hy*abs(s)
            lateral = abs(across) - width - hx*abs(s) - hy*abs(c)
            x_gap = abs(x) - hx - length*abs(c) - width*abs(s)
            y_gap = abs(y) - hy - length*abs(s) - width*abs(c)
            separating = np.maximum.reduce([longitudinal, lateral, x_gap, y_gap])
            best[p[separating <= 0.]] = 0.
            use = (separating > 0.) & (separating < best[p]) & (best[p] > 0.)
            p, x, y, c, s = (v[use] for v in (p, x, y, c, s))
            if len(p):
                along, across = along[use], across[use]
                # For disjoint rectangles the closest features include a vertex
                # of one rectangle and an edge of the other, including parallel edges.
                squared = best[p]**2
                for a, b in ((-1., -1.), (-1., 1.), (1., -1.), (1., 1.)):
                    dx = np.maximum(0., abs(a*length*c-b*width*s-x)-hx)
                    dy = np.maximum(0., abs(a*length*s+b*width*c-y)-hy)
                    squared = np.minimum(squared, dx*dx + dy*dy)
                    dl = np.maximum(0., abs(along+a*hx*c+b*hy*s)-length)
                    dw = np.maximum(0., abs(across-a*hx*s+b*hy*c)-width)
                    squared = np.minimum(squared, dl*dl + dw*dw)
                np.minimum.at(best, p, np.sqrt(squared))
        return best - bend

    def _inside_paint(self, xy, reference, lane):
        allowed = np.ones(xy.shape[:2],bool)
        for side,rail in ((1,lane.left),(-1,lane.right)):
            kinds = {p[0]:s[0 if side==1 else 1] for p,s in zip(lane.center,lane.boundary_sources)}
            paint = np.array([p for p in rail if kinds.get(p[0])=="paint"])
            if len(paint)<2:
                continue
            xs,ys = xy[...,0],xy[...,1]
            j = np.searchsorted(paint[:,0],xs)
            valid = (j>0)&(j<len(paint))
            j = j.clip(1,len(paint)-1)
            a,b = paint[j-1],paint[j]
            dx = b[...,0]-a[...,0]
            slope = (b[...,1]-a[...,1])/dx
            boundary = a[...,1]+slope*(xs-a[...,0])
            nearby = valid & (dx<=1.7) & (abs(reference[:,1]-boundary)<3.2)
            gap = side*(boundary-ys)/np.hypot(1.,slope)
            allowed &= ~nearby | (gap>=self.car.boundary_offset(minimum=True))
        return allowed
