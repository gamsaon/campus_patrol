"""Estimate along-route bias from a photographed lamp AND an observed stop stripe.

No lamp colour interpretation, no release authority, no simulator events and
no direct update of the normal visual-fix watchdog.
"""
from collections import deque
from math import isfinite
from statistics import median

from patrol_limits import CLEAR_FRAMES


def measured_bias(gate, observation):
    """Invert only one monotone segment within this calibrated approach."""
    if (gate["id"] != observation.get("signal") or gate["turn"] != observation.get("turn")
            or observation.get("line_source") != "stripe"
            or observation.get("status") not in ("no_match", "confirmed", "pending", "unreadable")):
        return None
    line, s = observation.get("line_m"), observation.get("station_m")
    samples = gate["samples"]
    if (line is None or s is None or not 3.25 <= line <= 16.
            or not samples[0][0] <= s <= samples[-1][0]):
        return None
    from_line = gate["line_plan_m"] - line - s
    if abs(from_line) > 3.5:
        return None
    valid = []
    for c in observation.get("candidates", ()):
        if not isinstance(c, dict):
            return None
        z = c.get("z_m")
        if (z is None or not 4. < z < 23. or not .50 <= c.get("confidence", 0.) <= 1.
                or c.get("valid", 0) < 5 or not 0 <= c.get("spread_mm", 501) <= 500
                or set(c.get("reasons", ())) - {"position", "depth"}):
            continue
        pairs = [(a, b) for a, b in zip(samples, samples[1:]) if a[3] >= z > b[3]]
        if len(pairs) != 1:
            continue
        a, b = pairs[0]
        ratio = (z-a[3])/(b[3]-a[3])
        at, u, v = [p+(q-p)*ratio for p, q in zip(a[:3], b[:3])]
        x, y = c["uv"]
        if not abs(x-u) <= 12 or not abs(y-v) <= 8:
            continue
        valid.append(at-s)
    if len(valid) != 1 or abs(valid[0]-from_line) > .45:
        return None
    delta = (from_line+valid[0])*.5
    return delta if isfinite(delta) and abs(delta) <= 3.5 else None


class SignalLandmark:
    """Bound a longitudinal correction. Require three fresh agreeing exposures."""
    def __init__(self):
        self.stamp = -1
        self.signal = None
        self.series = deque(maxlen=3)
        self.spent = self.step = self.total = 0.
        self.count = 0
        self.last_update = float("-inf")
        self.delta = None

    def update(self, now, odom_stamp, station, gate, packet, ctrl):
        self.step = 0.
        self.delta = None
        if (not gate or not packet or not ctrl.observed or ctrl.contact is not None
                or ctrl.clear_count < CLEAR_FRAMES):
            self.series.clear()
            return 0.
        if self.signal != gate["id"]:
            self.signal, self.spent = gate["id"], 0.
            self.series.clear()
        try:
            stamp = int(packet["stamp_ns"])
            if stamp <= self.stamp:
                return 0.
            if stamp-self.stamp > 350_000_000:
                self.series.clear()
            self.stamp = stamp
            if (0 <= now-packet["received"] <= .30 and -.10 <= odom_stamp-stamp*1e-9 <= .40
                    and -.5 <= station-packet["station_m"] <= 4.):
                self.delta = measured_bias(gate, packet)
        except (KeyError, ValueError, TypeError, OverflowError):
            self.series.clear()
            return 0.
        if self.delta is None:
            self.series.clear()
            return 0.
        self.series.append(self.delta)
        if len(self.series) < 3 or max(self.series)-min(self.series) > .55:
            return 0.
        bias = median(self.series)
        if abs(bias) < .80 or bias*self.delta <= 0. or abs(self.delta) < .55:
            return 0.
        bound = min(.20, max(0., 3.5-self.spent))
        if bound <= 1.e-6:
            return 0.
        self.step = max(-bound, min(bound, .25*self.delta))
        self.spent += abs(self.step)
        self.total += self.step
        self.count += 1
        self.last_update = now
        return self.step
