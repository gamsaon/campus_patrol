"""WS5 AvSim-only longitudinal control. No ROS publishers or simulator events."""
from dataclasses import dataclass
from math import isfinite, sqrt
from typing import Optional

from patrol_limits import (BRAKE_DECEL_MPS2, CLEAR_FRAMES, CREEP_APPROACH_M,
                           CREEP_MPS, CREEP_TARGET_MPS, GRID_TIMEOUT_S, REACTION_TIME_S,
                           RESUME_ACCEL_MPS2, SHOULDER_KMH, SHOULDER_PASS_M, SPEED_LIMIT_KMH,
                           STOP_GAP_M, YIELD_GAP_M)


@dataclass(frozen=True)
class Observation:
    stamp_ns: int
    received: float               # monotonic clock of the input camera batch
    contact_s: Optional[float]    # rear-axle path station at first body overlap
    free: bool                    # road was actually observed at the last hit
    crossing: bool = False
    parked_s: Optional[float] = None  # path station when bumper reaches the parked car
    walk_cap: Optional[float] = None
    yielding: bool = False


class BrakeMotion:
    """Recover travel hidden by a locked wheel only during a commanded stop.

    Unity produces one IMU per 10 ms physics step. Several samples may carry
    the same rendering timestamp. Consume each message once in arrival order.
    """
    def __init__(self):
        self.speed = self.travel = self.extra = self.until = 0.
        self.started = False
        self.powered = False

    def begin(self, now, speed):
        self.speed = max(0., speed)
        self.travel = 0.
        self.started = False
        self.powered = False
        self.until = now + speed / BRAKE_DECEL_MPS2 + .35

    def sample(self, now, acceleration):
        if self.speed <= 0 or now >= self.until:
            self.speed = 0.
            return
        if not isfinite(acceleration):
            return
        if not self.started:
            if acceleration > -3.:
                return
            self.started = True
        updated = max(0., self.speed + .01 * min(0., acceleration))
        self.travel += .005 * (self.speed + updated)
        self.speed = updated if updated > .12 else 0.

    def displacement(self, wheel, speed=0.):
        # Do not add the same interval twice. Raw wheel logs are kept unchanged.
        used = max(wheel, self.travel)
        self.extra += used - wheel
        self.travel = 0.
        if self.powered and self.started and speed > .15 and speed >= .75*self.speed:
            # A short zero-speed command can be followed by propulsion before
            # the car stops. Stop integrating as soon as the wheels recover.
            self.speed = 0.
        return used


def creep_cap(speed):
    """Reduce motor demand as wheel speed rises. Zero is reserved for braking."""
    error = CREEP_TARGET_MPS - speed
    return min(CREEP_MPS, max(.5 * CREEP_TARGET_MPS, CREEP_TARGET_MPS + error))


class ObstacleStop:
    """Cap the existing command. Only new, valid ground observations release a hold."""
    def __init__(self):
        self.state = "START"
        self.observed = False
        self.last_stamp = -1
        self.last_received = self.last_tick = None
        self.contact = self.gap = self.age = None
        self.clear_count = 0
        self.brake_until = None
        self.restarting = False
        self.ramp = 0.
        self.slide = BrakeMotion()
        self.waiting = False
        self.brake_m = 0.
        self.cap = None
        self.stops = 0
        self.crossing = False
        self.shoulder_until = None
        self.yielding = False
        self.shoulder_ramp = None
        self.last_zero = False
        self.reacquiring = False
        self.reacquire_start = None
        self.reacquire_m = 0.
        self.fix_time = self.still_at = None
        self.paused_s = self.total_paused_s = 0.

    def visual_elapsed(self, now, last_fix, wheel_m, speed, sensors_ok):
        """Charge the localization timeout for everything except verified rest.

        Count only intervals bounded by two fresh, stationary HOLD samples.
        Keep the actual image timestamp and all travel limits independent.
        """
        if last_fix != self.fix_time:
            self.fix_time = last_fix
            self.still_at = self.reacquire_start = None
            self.paused_s = self.reacquire_m = 0.
        travel = wheel_m + self.slide.extra
        still = (self.state == "HOLD" and self.observed and sensors_ok
                 and abs(speed) < .05 and self.slide.speed < .05)
        if still and self.still_at is not None:
            then, position = self.still_at
            if 0 < now - then <= GRID_TIMEOUT_S and abs(travel - position) <= .0001:
                self.paused_s += now - then
                self.total_paused_s += now - then
        self.still_at = (now, travel) if still else None
        if self.reacquiring and self.reacquire_start is None:
            self.reacquire_start = travel
        if self.reacquire_start is not None:
            self.reacquire_m = travel - self.reacquire_start
        return now - last_fix - self.paused_s

    def observe_command(self, now, speed, command):
        # A short upstream brake pulse also locks the front wheels. Account
        # for that motion without taking over the separate traffic logic.
        if command == 0. and not self.last_zero and speed > .15 and self.slide.speed <= 0.:
            self.slide.begin(now, speed)
        self.slide.powered = command > 0.
        self.last_zero = command == 0.

    def _brake(self, now, v):
        if self.brake_until is None:
            self.brake_until = now + REACTION_TIME_S + v / BRAKE_DECEL_MPS2
            self.slide.begin(now, v)

    def _observe(self, frame, now, odom_time):
        if frame is None or frame.stamp_ns <= 0 or frame.stamp_ns < self.last_stamp:
            return False
        self.age = now - frame.received
        elapsed = odom_time - frame.stamp_ns * 1.e-9
        if not (0 <= self.age <= GRID_TIMEOUT_S and -.10 <= elapsed <= GRID_TIMEOUT_S):
            return False
        if frame.contact_s is not None and not isfinite(frame.contact_s):
            return False
        if frame.stamp_ns == self.last_stamp:
            return self.last_received == frame.received
        if self.last_received is not None:
            if frame.received <= self.last_received:
                return False
            if (frame.received - self.last_received > GRID_TIMEOUT_S or
                    (frame.stamp_ns - self.last_stamp)*1.e-9 > GRID_TIMEOUT_S):
                self.clear_count = 0
        self.last_stamp, self.last_received = frame.stamp_ns, frame.received
        if frame.parked_s is not None and isfinite(frame.parked_s):
            end = frame.parked_s + SHOULDER_PASS_M
            if self.shoulder_until is None or end > self.shoulder_until:
                self.shoulder_until = end
        if frame.contact_s is not None:
            # Retain the larger gap through a missed class label on the same target.
            same = self.contact is not None and abs(self.contact-frame.contact_s) <= 1.
            self.yielding = frame.yielding or (self.yielding and same)
            self.contact = frame.contact_s
            self.crossing = self.crossing or frame.crossing
            self.clear_count = 0
        elif frame.free:
            self.clear_count = min(CLEAR_FRAMES, self.clear_count + 1)
        else:
            self.clear_count = 0
        return True

    def limit(self, now, odom_time, station, speed, frame, upstream, *, visual_lost=False):
        """Return a nonnegative speed no greater than the path/signal command."""
        if not visual_lost:
            self.reacquiring = False
        dt = 0. if self.last_tick is None else min(.10, max(0., now-self.last_tick))
        self.last_tick = now
        self.age = None
        self.waiting = False
        self.observed = self._observe(frame, now, odom_time)
        if not self.observed:
            self.clear_count = 0
        hit = self.observed and frame.contact_s is not None
        self.gap = None if self.contact is None else self.contact - station
        v = max(0., speed, self.slide.speed)
        self.brake_m = v * REACTION_TIME_S + v*v / (2 * BRAKE_DECEL_MPS2) + .12
        # Do not release on a single disappearance, missing floor, or an expired map.
        unknown = not self.observed or (not hit and not frame.free)
        target_gap = YIELD_GAP_M if self.yielding else STOP_GAP_M
        if unknown or self.crossing or (self.gap is not None and self.gap-target_gap <= self.brake_m):
            if v > .15:
                self._brake(now, v)

        if self.brake_until is not None and (now < self.brake_until or v > .15):
            self.state, self.cap = "BRAKE", 0.
            return 0.
        self.brake_until = None
        if unknown:
            self.state, self.cap = "UNKNOWN", 0.
            return 0.

        pending = self.contact is not None or self.state in ("BRAKE", "HOLD", "UNKNOWN", "CLEAR")
        if not hit and pending:
            if self.clear_count < CLEAR_FRAMES:
                self.state, self.cap = "CLEAR", 0.
                if v > .15:
                    self._brake(now, v)
                return 0.
            if self.contact is not None and visual_lost:
                self.reacquiring = True
            self.contact = self.gap = None
            self.crossing = self.yielding = False
            self.restarting, self.ramp = True, 0.

        if hit:
            remaining = self.gap - target_gap
            # At rest the calculated brake distance shrinks. Do not restart
            # on a single 10 cm grid step immediately after the brake releases.
            near_stop = self.state in ("BRAKE", "HOLD", "CLEAR", "UNKNOWN") and remaining <= .40 + 1.e-6
            # After a yield brake, the closest occupied cell can jump to
            # the next visible part of an object. Keep the real contact in
            # HOLD, not a request to creep into it. Only verified stationary
            # time is excluded by visual_elapsed(). Unknown grids still stop.
            yield_hold = (self.yielding and self.last_zero and v <= .15
                          and self.state in ("BRAKE", "HOLD", "CLEAR"))
            if self.crossing or remaining <= self.brake_m or near_stop or yield_hold:
                if self.state != "HOLD":
                    self.stops += 1
                self.state, self.cap = "HOLD", 0.
                self.waiting = True
                return 0.
            # Lower positive speed requests only slow the simulated motor.
            # The hard stop above explicitly commands zero, even on the first frame.
            if remaining <= CREEP_APPROACH_M or visual_lost:
                self.state, self.cap = "CREEP", creep_cap(v)
            else:
                self.state = "SLOWDOWN"
                self.cap = sqrt(CREEP_MPS**2 + 2 * 3.2 * (remaining - CREEP_APPROACH_M))
        elif self.reacquiring:
            self.state, self.cap = "REACQUIRE", creep_cap(v)
        else:
            self.state, self.cap = "DRIVE", None
        if (frame.walk_cap is not None and 0 < frame.walk_cap < upstream
                and (self.cap is None or frame.walk_cap < self.cap)):
            self.state, self.cap = "WALK", frame.walk_cap
        # The near face leaves the front camera before the blind side is clear.
        # Keep the cap by travelled route distance, even through a long red light.
        if self.shoulder_until is not None:
            slow = SHOULDER_KMH / 3.6
            if station < self.shoulder_until:
                self.shoulder_ramp = None
                if self.cap is None or slow < self.cap:
                    self.state, self.cap = "SHOULDER", slow
            else:
                self.shoulder_until = None
                self.shoulder_ramp = min(v, slow)
        if self.shoulder_ramp is not None:
            # Keep a separate rising ceiling through a temporary curve limit.
            # Otherwise reaching 3.1 m/s on the bend can release 10.8 m/s one tick later.
            self.shoulder_ramp += RESUME_ACCEL_MPS2 * dt
            if self.shoulder_ramp >= SPEED_LIMIT_KMH / 3.6:
                self.shoulder_ramp = None
            elif self.shoulder_ramp < upstream and (self.cap is None or self.shoulder_ramp < self.cap):
                self.state, self.cap = "RESUME", self.shoulder_ramp
        if self.restarting:
            if self.cap is None:
                self.state = "RESUME"
            self.ramp = min(upstream, self.ramp + RESUME_ACCEL_MPS2 * dt)
            if self.cap is not None:
                self.ramp = min(self.ramp, self.cap)
            self.cap = self.ramp
            if not self.reacquiring and upstream > 0. and self.ramp >= upstream and v > .15:
                self.restarting = False
        return upstream if self.cap is None else min(upstream, self.cap)
