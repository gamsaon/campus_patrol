"""Longitudinal limits for the WS5 camera-controlled approaches."""
import json
from collections import deque
from math import sqrt
from pathlib import Path
from paths import RAM
from statistics import median

from patrol_limits import GREEN_CREEP_MPS, GREEN_CREEP_S


REFERENCE = Path(__file__).with_name("signal_reference.json")
DECISION = (RAM / "ws5_signal_decision.json")
FRONT_M = 2.05  # base_link (body centre) to front bumper
RESERVE_M = 1.00
FRESH_S = 0.40


def publish_decision(result, received, path=DECISION):
    """Publish the last exposure as a single atomic, container-local update."""
    fields = {k: result[k] for k in ("stamp_ns", "station_m", "signal", "turn",
                                     "status", "color", "line_m")}
    if result.get("line_source") == "stripe" and "candidates" in result:
        # Optional geometric observations only. SignalStop.accept still
        # requires a fresh, confirmed colour from the original detector.
        fields.update(line_source="stripe", candidates=result["candidates"])
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(dict(fields, received=received), allow_nan=False))
    temp.replace(path)


def read_decision(path=DECISION):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


class SignalStop:
    """Keep a stop latched until a new, confirmed green for this approach."""
    def __init__(self, source=REFERENCE):
        # The observer checks the plan hashes and turn directions before startup.
        self.gates = json.loads(source.read_text())["approaches"]
        previous = -1.
        for a in self.gates:
            start, end = a["samples"][0][0], a["samples"][-1][0]
            if not previous < start < a["line_plan_m"] - FRONT_M <= end + .05:
                raise ValueError("Stop line is outside the signal observation window")
            previous = end
        self.passed = 0
        self.last_stamp = -1
        self.lines = deque(maxlen=3)
        self.latched = False
        self.finishing_stop = False
        self.still_since = None
        self.creep_since = None
        self.cleared_creep_until = None
        self.reset_output()

    def reset_output(self):
        self.color = "unknown"
        self.number = self.gap = self.line = self.age = None
        self.waiting = False

    def accept(self, gate, packet, now, odom_stamp, station):
        if not packet:
            return
        try:
            if packet["signal"] != gate["id"] or packet["turn"] != gate["turn"]:
                return
            stamp = packet["stamp_ns"]
            age = now - packet["received"]
            s = packet["station_m"]
            if not (0 <= age <= FRESH_S and -.10 <= odom_stamp - stamp * 1e-9 <= FRESH_S
                    and stamp >= self.last_stamp and stamp > 0
                    and gate["samples"][0][0] <= s <= gate["samples"][-1][0]
                    and -.5 <= station - s <= 4.0):
                return
            self.age = age
            d = packet["line_m"]
            if stamp > self.last_stamp:
                self.last_stamp = stamp
                # Propagate the stripe using along-track displacement. Do not
                # add the rear-axle offset again: d already starts at base_link.
                if (d is not None and 3.25 <= d <= 16.0
                        and abs(s + d - gate["line_plan_m"]) <= 1.5):
                    self.lines.append(s + d)
            if packet["status"] == "confirmed" and packet["color"] in ("red", "yellow", "green"):
                self.color = packet["color"]
        except (TypeError, KeyError, OverflowError):
            return

    def limit(self, station, now, odom_stamp, speed, packet):
        self.reset_output()
        if self.cleared_creep_until is not None:
            if now < self.cleared_creep_until:
                return GREEN_CREEP_MPS, "signal_green_creep"
            self.cleared_creep_until = None
        if self.passed == len(self.gates):
            return None, "drive"
        gate = self.gates[self.passed]
        # A fast approach can require more braking distance than the lamp's
        # visibility range. Apply the same speed envelope before detection.
        approaching = station < gate["samples"][0][0]
        if approaching and (gate["turn"] != "right" or gate["line_plan_m"] - station > 75.):
            return None, "drive"
        self.number = gate["id"]
        previous_stamp = self.last_stamp
        self.accept(gate, packet, now, odom_stamp, station)
        self.line = median(self.lines) if len(self.lines) >= 2 else gate["line_plan_m"]
        self.gap = self.line - station - FRONT_M
        remaining = self.gap - RESERVE_M
        # Do not switch abruptly from braking to acceleration over the last
        # metre when the lamp changes. Require a fresh reading at rest.
        if self.color in ("red", "yellow") and (gate["step"] == "start" or remaining <= 1.20):
            self.finishing_stop = True
        if self.creep_since is not None and (self.color != "green"
                                             or (self.last_stamp - previous_stamp)*1e-9 > FRESH_S):
            self.creep_since = self.still_since = None
        if self.finishing_stop and self.creep_since is None:
            if abs(speed) >= .15:
                self.still_since = None
            elif self.still_since is None:
                self.still_since = now
            if (self.color == "green" and self.still_since is not None
                    and now >= self.still_since + .30 and now - self.age >= self.still_since):
                # Once rolling, do not apply the at-rest check again on every tick.
                self.creep_since = now
                self.latched = True
        if self.creep_since is not None and now - self.creep_since < GREEN_CREEP_S:
            # The lamp can leave the calibrated image before creep ends on
            # a downhill approach. Commit only while moving across on green.
            if self.color == "green" and self.gap <= 0. and speed >= .15:
                self.cleared_creep_until = self.creep_since + GREEN_CREEP_S
                self.passed += 1
                self.lines.clear()
                self.latched = self.finishing_stop = False
                self.still_since = self.creep_since = None
            # A ceiling, never a minimum. Obstacle and sensor stops still win.
            return GREEN_CREEP_MPS, "signal_green_creep"
        if self.color == "green" and (not self.finishing_stop or self.creep_since is not None):
            self.latched = False
            self.finishing_stop = False
            self.still_since = self.creep_since = None
            # The detector leaves its calibrated window as the bumper crosses.
            # Do not re-apply the brake on losing the light inside the junction.
            if self.gap <= .25 and speed >= .15:
                self.passed += 1
                self.lines.clear()
            return None, "signal_go"

        if self.latched or gate["step"] == "start" or remaining <= .20:
            self.latched = True
            self.waiting = self.color in ("red", "yellow")
            if self.color == "green":
                return 0., "signal_settle"
            return 0., "signal_hold" if self.waiting else "signal_unknown"
        # v^2 / (2a) + response_time * v <= available travel.
        decel, delay = 2.15, .39
        cap = sqrt((decel * delay)**2 + 2 * decel * remaining) - decel * delay
        return cap, "signal_approach" if approaching else "signal_brake"
