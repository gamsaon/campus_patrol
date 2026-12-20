"""AvSim school-zone evidence and a speed cap for the WS5 mission lap."""
from dataclasses import dataclass
from math import cos, sin, sqrt

import cv2
import numpy as np

from patrol_depth import box_depth, camera_model
from patrol_limits import (SCHOOL_DECEL_MPS2, SCHOOL_LOSS_S, SCHOOL_SETTLE_S,
                           SCHOOL_TARGET_KMH, SPEED_LIMIT_KMH)
from signal_stop import FRONT_M
from vision_lab.perception_markers import school_starts

ZONE_MPS = SCHOOL_TARGET_KMH / 3.6
MAX_FRAME_GAP_S = .45
MIN_STRIPE_ROWS = 8
NORMAL_RED_MAX_V = 190  # brighter paint needs the start sign and a depth-checked road
SCAN_ROWS = np.r_[228:280, 280:460:4]  # denser sampling where the lines recede


@dataclass(frozen=True)
class SchoolView:
    stamp_ns: int
    sign: str = ""
    gap_m: float | None = None   # bumper to sign at exposure, along vehicle heading
    white_rows: int = 0
    yellow_rows: int = 0
    # The image worker has no control state. Keep the two alternatives from
    # the *same* exposure so that a late frame cannot arm a zone by itself.
    rows_with_bright: tuple[int, int] | None = None

    def stripe_rows(self, armed):
        if armed and self.rows_with_bright is not None:
            return self.rows_with_bright
        return self.white_rows, self.yellow_rows


def _sign(hsv, depth_mm, camera):
    """Only the red ring above a wide yellow panel is an entry cue."""
    boxes = list(school_starts(hsv))
    if boxes:
        # Sample within the painted face, away from the seam between the panels.
        x0, y0, x1, y1 = boxes[0]
        box = x0, y0, x1, (y0+y1)//2
        kind = "start"
    else:
        # Front 640x480. Exclude the ground and most of the opposite lane.
        yellow = cv2.inRange(hsv[60:228, 300:], (15, 85, 45), (43, 255, 255))
        yellow = cv2.morphologyEx(yellow, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        candidates = []
        for x, y, w, h, area in cv2.connectedComponentsWithStats(yellow)[2][1:]:
            x, y, w, h = int(x)+300, int(y)+60, int(w), int(h)
            if not (12 <= w <= 110 and y > 60 and y+h < 228 and x+w < 640
                    and area >= .72*w*h):
                continue
            if .43 <= h/w <= .79 and x > 320 and y >= .86*w:
                # Small distant rings can merge after the legacy 5x5 closing.
                hue, sat, val = cv2.split(hsv[y-int(.86*w):y, x:x+w])
                red = ((hue < 14) | (hue > 165)) & (sat >= 40) & (val >= 23)
                if .06 <= red.mean() <= .51 and (sat < 45).mean() >= .25:
                    candidates.append(("start", (x, y, x+w, y+h)))
        if len(candidates) != 1:
            return "", None
        kind, box = candidates[0]
    if depth_mm is None:
        return kind, None
    sample = box_depth(depth_mm, box)
    if sample["reasons"]:
        return kind, None
    z = sample["z_m"]
    u, v = sample["uv"]
    right = (u-camera.cx)*z/camera.fx
    ahead = z*(cos(camera.pitch_rad) + (camera.cy-v)/camera.fy*sin(camera.pitch_rad))
    gap = ahead + camera.camera_x_m - FRONT_M
    if not (-1.2 <= right <= 6. and 0 < gap < 36.):
        return "", None
    return kind, gap


def _stripe_rows(line, red):
    """Count scan lines with a thin marking immediately followed by red paint."""
    edges = np.diff(line.astype(np.int8), axis=1, prepend=np.int8(0), append=np.int8(0))
    rows, left = np.nonzero(edges == 1)
    _, right = np.nonzero(edges == -1)
    width = right-left
    # The stripe's apparent width increases towards the bumper.
    nominal = (SCAN_ROWS[rows]-212)*.075
    keep = (width >= nominal*.40) & (width <= nominal*1.85) & (right < line.shape[1]-4)
    rows, right, width = rows[keep], right[keep], width[keep]
    if not len(rows):
        return 0
    offsets = np.rint(width[:, None]*np.array([.35, .65, .95, 1.25, 1.55])).astype(int)
    x = right[:, None]+offsets
    inside = x < line.shape[1]
    hits = inside & red[rows[:, None], x.clip(max=line.shape[1]-1)]
    return len(np.unique(rows[hits.sum(axis=1) >= 3]))


def detect(rgb, depth_mm, k, stamp_ns):
    """Consume a matched 640x480 front exposure in the perception worker."""
    camera = camera_model("front", k)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    sign, gap = _sign(hsv, depth_mm, camera)
    # In this lane both the shoulder and our side of the centre line lie
    # to the right of their respective markings in image coordinates.
    h, s, v = cv2.split(hsv[SCAN_ROWS])
    white = (s <= 54) & (v >= 78)
    yellow = (h >= 14) & (h <= 39) & (s >= 80) & (v >= 22)
    red = ((h <= 10) | (h >= 168)) & (s >= 70) & (v >= 23)
    if depth_mm is not None:
        rows = SCAN_ROWS.astype(np.float32)[:, None]
        z = depth_mm[SCAN_ROWS] * np.float32(.001)
        height = camera.height_m - z*(sin(camera.pitch_rad)
                                     + (rows-camera.cy)/camera.fy*cos(camera.pitch_rad))
        ground = np.abs(height) < .32
        white &= ground
        yellow &= ground
        red &= ground

    def counts(mask):
        return (_stripe_rows(white[:, 300:], mask[:, 300:]),
                _stripe_rows(yellow[:, :380], mask[:, :380]))

    normal = counts(red & (v <= NORMAL_RED_MAX_V))
    # Count dark and sunlit pixels together at the same five samples. A
    # partially shaded row must never count twice, even at a shadow edge.
    expanded = None
    if depth_mm is not None and np.any(red & (v > NORMAL_RED_MAX_V)):
        expanded = counts(red)
    return SchoolView(stamp_ns, sign, gap, *normal, rows_with_bright=expanded)


class SchoolZone:
    """Only a start sign arms the limit. A red roadside stripe renews it."""
    columns = ("school_state", "school_cap_mps", "school_sign", "school_sign_gap_m",
               "school_white_rows", "school_yellow_rows", "school_missing_s", "school_stamp_ns",
               "school_white_rows_v190", "school_yellow_rows_v190")

    def __init__(self):
        self.state = "NORMAL"
        self.cap = self.entry = self.last_seen = None
        self.view = SchoolView(0)
        self.missing = 0.
        self.entries = self.releases = 0

    def _observe(self, view, at, when):
        self.view = view
        if self.state == "NORMAL":
            if view.sign != "start":
                return
            self.entries += 1
            self.state = "APPROACH"
            self.entry = None
        if self.state == "APPROACH" and view.sign == "start":
            self.last_seen = when
            if view.gap_m is not None:
                mark = at + view.gap_m
                self.entry = mark if self.entry is None else min(mark, self.entry)
        if max(view.stripe_rows(armed=True)) >= MIN_STRIPE_ROWS:
            self.last_seen = when
        if self.entry is None:
            # Missing or mixed sign depth calls for the low cap immediately.
            self.state = "ZONE"

    def limit(self, now, odom_time, wheel_m, speed, view=None):
        """Advance at control rate. Replaying the same exposure cannot renew the timer."""
        self.missing = 0.
        if view is not None and view.stamp_ns > self.view.stamp_ns:
            lag = odom_time-view.stamp_ns*1e-9
            if -.10 <= lag <= MAX_FRAME_GAP_S:
                lag = max(0., lag)
                self._observe(view, wheel_m-lag*speed, now-lag)
        if self.state in ("APPROACH", "ZONE"):
            self.missing = max(0., now-self.last_seen)
            if self.missing >= SCHOOL_LOSS_S:
                # Drop only this limit. The existing route, signal and obstacle
                # decisions still apply in the very same control cycle.
                self.state = "NORMAL"
                self.cap = self.entry = self.last_seen = None
                self.releases += 1
                return None
        if self.state == "APPROACH":
            room = self.entry-wheel_m-1.5-.20*speed
            if room <= 0:
                self.state = "ZONE"
            else:
                # Allow wheel speed to settle before the sign. Keep observing
                # the sign during this interval, including in slow traffic.
                approach = max(0., room-ZONE_MPS*SCHOOL_SETTLE_S)
                planned = sqrt(ZONE_MPS**2 + 2*SCHOOL_DECEL_MPS2*approach)
                self.cap = min(planned, self.cap if self.cap is not None else SPEED_LIMIT_KMH/3.6)
        if self.state == "ZONE":
            self.cap = ZONE_MPS
        return self.cap

    def log_row(self):
        v = self.view
        rows = v.stripe_rows(armed=self.state in ("APPROACH", "ZONE"))
        return (self.state, self.cap, v.sign, v.gap_m, *rows,
                round(self.missing, 3), v.stamp_ns, v.white_rows, v.yellow_rows)
