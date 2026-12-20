"""Stationary and restart checks for the WS5 simulator. No command publisher."""
from collections import deque
from math import hypot, isfinite

from patrol_limits import CLEAR_FRAMES, CREEP_TARGET_MPS, GRID_TIMEOUT_S, REACQUIRE_M


class RestartCheck:
    """Remember the start of a recovery across one-off matches and re-blocks."""
    columns = ["rest_verified", "restart_active", "restart_fixes", "restart_m",
               "restart_events", "restart_confirmed", "restart_reason"]

    def __init__(self):
        self.rest = self.active = False
        self.since = self.anchor = self.start = self.opened = None
        self.travel = 0.
        self.count = self.confirmed = 0
        self.follow_until = None
        self.samples = deque(maxlen=3)
        self.stamp = -1
        self.reason = "drive"

    def needs_depth(self, ctrl, fix_age=0.):
        # Bring in synchronized 3D checks before the existing 0.85 s
        # localization speed cap, even when there is no object on the road.
        return (fix_age >= .45 or self.active or self.follow_until is not None or ctrl.contact is not None or ctrl.reacquiring
                or ctrl.state in ("HOLD", "BRAKE", "CLEAR"))

    def observe(self, now, stamp, correction, accepted):
        """Only ordinary map fixes from distinct camera exposures can confirm a pose."""
        if not self.active or stamp <= self.stamp:
            return
        self.stamp = stamp
        if not accepted or correction is None or not all(isfinite(x) for x in correction):
            self.samples.clear()
            return
        x, y = correction
        if (self.samples and (now-self.samples[-1][0] > .32
                              or any(hypot(x-a, y-b) > .20 for _, a, b in self.samples))):
            self.samples.clear()
        self.samples.append((now, x, y))

    def limit(self, now, ctrl, speed, travel, fresh, target, *, stop_requested):
        """Never add speed. First look while still, then permit a bounded open-road crawl."""
        if self.follow_until is not None and travel >= self.follow_until:
            self.follow_until = None
        stationary = (fresh and ctrl.observed and ctrl.last_zero and abs(speed) < .05
                      and ctrl.slide.speed < .05)
        if stationary:
            if self.since is None or abs(travel-self.anchor) > .001:
                self.since, self.anchor = now, travel
            self.rest = now-self.since >= .20
        else:
            self.rest, self.since = False, None

        if stationary and stop_requested and not self.active:
            self.active = True
            self.samples.clear()
            self.start = self.opened = None
            self.count += 1
            self.travel = 0.
        if not self.active:
            return target
        if self.start is not None:
            self.travel = max(self.travel, travel-self.start)
        if self.samples and now-self.samples[-1][0] > .32:
            self.samples.clear()
        if not fresh or not ctrl.observed or ctrl.clear_count == 0:
            self.samples.clear()
        if self.travel >= REACQUIRE_M:
            self.reason = "distance"
            return 0.
        # No moving until actual clearance. A new contact may start a new
        # observation window but must never reset unverified travel.
        # Some ordinary vehicle stops brake early, then approach the original
        # 3 m gap slowly. This is still the approach, never a release after
        # clearance. A crossing or a new block during recovery cannot use it.
        if (target > 0. and fresh and ctrl.observed and self.start is None and
                ctrl.contact is not None and ctrl.state in ("CREEP", "SLOWDOWN")
                and not ctrl.crossing and not getattr(ctrl, "yielding", False)):
            self.reason = "approach"
            return min(target, CREEP_TARGET_MPS)
        if target <= 0. or not fresh or not ctrl.observed or ctrl.clear_count < CLEAR_FRAMES:
            self.opened = None
            self.reason = "waiting"
            return 0.
        if len(self.samples) == self.samples.maxlen:
            self.active = False
            self.confirmed += 1
            # Continue looking at depth-compensated keypoints during the
            # first few metres, without extending any watchdog.
            self.follow_until = travel + REACQUIRE_M
            self.reason = "verified"
            return target
        if self.opened is None:
            self.opened = now
        # Don't drive away as the first strong stationary fixes arrive.
        # Allow up to two more camera intervals before moving for parallax.
        collecting = self.start is None and self.rest and bool(self.samples)
        if now-self.opened < (.67 if collecting else .35):
            self.reason = "check"
            return 0.
        if self.start is None:
            self.start = travel
        self.reason = "creep"
        return min(target, CREEP_TARGET_MPS)

    def row(self):
        return [int(self.rest), int(self.active), len(self.samples), round(self.travel, 4),
                self.count, self.confirmed, self.reason]
