"""Vehicle envelope used to offset a visible ground boundary in metres."""

from dataclasses import dataclass, fields

import numpy as np


@dataclass(frozen=True)
class VehicleGeometry:
    body_width_m: float = 1.75
    body_length_m: float = 4.10
    wheelbase_m: float = 2.50
    rear_axle_offset_m: float = 1.25
    track_width_m: float = 1.40
    tire_width_m: float = 0.466667
    wheel_radius_m: float = 0.35
    steering_limit_rad: float = 0.60
    boundary_margin_m: float = 0.40
    minimum_margin_m: float = 0.12
    curb_tracking_allowance_m: float = 0.20

    def __post_init__(self):
        for f in fields(self):
            value = getattr(self, f.name)
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{f.name} must be a positive finite value")
        if self.rear_axle_offset_m >= self.wheelbase_m or self.steering_limit_rad >= np.pi/2:
            raise ValueError("Invalid axle location or steering limit")
        if self.minimum_margin_m > self.boundary_margin_m:
            raise ValueError("The minimum clearance exceeds the single-boundary clearance")

    @classmethod
    def from_config(cls, config):
        return cls(**{f.name: float(config[f.name]) for f in fields(cls) if f.name in config})

    def wheel_half_width(self, steer):
        angle = np.abs(steer)
        return (self.track_width_m/2 + self.tire_width_m/2*np.cos(angle)
                + self.wheel_radius_m*np.sin(angle))

    def inner_steer(self, curvature):
        k = np.minimum(np.abs(curvature),np.tan(self.steering_limit_rad)/self.wheelbase_m)
        return np.arctan2(self.wheelbase_m*k,1.-self.track_width_m/2*k)

    def boundary_offset(self, curvature=0., *, minimum=False):
        k = np.abs(curvature)
        # The inside front tire steers farther than the equivalent bicycle wheel.
        steer = self.inner_steer(k)
        width = self.wheel_half_width(steer)
        length = (max(self.rear_axle_offset_m,self.wheelbase_m-self.rear_axle_offset_m)
                  + self.wheel_radius_m*np.cos(steer) + self.tire_width_m/2*np.sin(steer))

        def swept(half_width, half_length):
            # Difference between the corner radius and centre-path radius,
            # written without division by curvature for the straight case.
            outer = 1. + k*half_width
            return half_width + k*half_length**2/(np.hypot(outer,k*half_length)+outer)

        margin = self.minimum_margin_m if minimum else self.boundary_margin_m
        return np.maximum(swept(width,length),swept(self.body_width_m/2,self.body_length_m/2)) + margin
