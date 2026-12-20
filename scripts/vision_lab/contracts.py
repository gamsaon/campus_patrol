"""Module interfaces. Metric positions use base_link (front x, left y)."""

from dataclasses import dataclass


Point = tuple[float, float]
Box = tuple[int, int, int, int]


@dataclass(frozen=True)
class CameraModel:
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int
    height_m: float
    pitch_rad: float
    camera_x_m: float = 0.0
    camera_y_m: float = 0.0
    yaw_rad: float = 0.0
    roll_rad: float = 0.0


def same_camera_mount(a: CameraModel | None, b: CameraModel | None, *,
                      max_pitch_diff_rad: float = 0.09,
                      max_roll_diff_rad: float = 0.14) -> bool:
    """True when two camera models share mount/intrinsics and differ only by small dynamic tilt."""
    if a is b:
        return True
    if a is None or b is None:
        return False
    return (a.fx == b.fx and a.fy == b.fy and a.cx == b.cx and a.cy == b.cy
            and a.width == b.width and a.height == b.height and a.height_m == b.height_m
            and a.camera_x_m == b.camera_x_m and a.camera_y_m == b.camera_y_m
            and a.yaw_rad == b.yaw_rad
            and abs(a.pitch_rad - b.pitch_rad) <= max_pitch_diff_rad
            and abs(a.roll_rad - b.roll_rad) <= max_roll_diff_rad)


@dataclass(frozen=True)
class Detection:
    kind: str
    confidence: float
    x_m: float | None
    y_m: float | None
    box: Box | None = None
    color: str | None = None


@dataclass(frozen=True)
class Lane:
    center: tuple[Point, ...]
    left: tuple[Point, ...]
    right: tuple[Point, ...]
    confidence: float
    stop_x: float | None = None
    # One (left, right) source per centre station in camera-only driving.
    # An empty side has no measured boundary.
    boundary_sources: tuple[tuple[str, str], ...] = ()
    crosswalk_x: float | None = None
    stop_source: str | None = None
    # Forward x reached by continuous, pavement-checked single-side support.
    single_boundary_support_m: float = 0.


@dataclass(frozen=True)
class Observation:
    stamp: float
    lane: Lane
    detections: tuple[Detection, ...]
    signal: str = "unknown"
    school_sign: str | None = None
    occluded: bool = False
    latency_ms: float = 0.0


@dataclass(frozen=True)
class EgoState:
    stamp: float
    x: float
    y: float
    yaw: float
    speed: float


@dataclass(frozen=True)
class Track:
    id: int
    kind: str
    x: float
    y: float
    vx: float
    vy: float
    confidence: float
    last_seen: float
    observations: int = 1
    detection_index: int | None = None


@dataclass(frozen=True)
class SceneState:
    stamp: float
    lane: Lane
    tracks: tuple[Track, ...]
    signal: str = "unknown"
    school_zone: bool = False
    occluded: bool = False
    unlocated_people: tuple[int, ...] = ()
    above_horizon_people: tuple[int, ...] = ()
    camera_x_m: float | None = None


@dataclass(frozen=True)
class PedestrianDecision:
    track_id: int | None
    detection_index: int | None
    state: str
    action: str
    distance_m: float | None = None
    speed_cap_mps: float | None = None


@dataclass(frozen=True)
class Waypoint:
    x: float
    y: float
    t: float
    v: float


@dataclass(frozen=True)
class MotionPlan:
    stamp: float
    valid_until: float
    trajectory: tuple[Waypoint, ...]
    stop_reasons: tuple[str, ...] = ()
    speed_limits: tuple[tuple[str, float], ...] = ()
    origin: EgoState | None = None
    pedestrians: tuple[PedestrianDecision, ...] = ()
    lane_speed_causes: tuple[str, ...] = ()
    steering_path: tuple[Point, ...] = ()


@dataclass(frozen=True)
class DriveCommand:
    speed: float
    steering: float
