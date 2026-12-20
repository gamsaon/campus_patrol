"""Stationary vehicle detection for the WS5 simulation batch only."""

from math import hypot, isfinite

STILL_SECONDS = 20.0
MOVE_METRES = 0.10
STILL_REASON = "stationary_20s"


class MotionWatch:
    """Count time from the first position or the last significant displacement."""

    def __init__(self):
        self.anchor = None
        self.since = None

    def observe(self, now, x, y):
        if not (isfinite(x) and isfinite(y)):
            return
        if self.anchor is None or hypot(x-self.anchor[0], y-self.anchor[1]) >= MOVE_METRES:
            self.anchor = (x, y)
            self.since = now

    def expired(self, now):
        return self.since is not None and now - self.since >= STILL_SECONDS
