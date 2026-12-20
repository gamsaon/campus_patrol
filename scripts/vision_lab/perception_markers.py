"""Visual marker candidates for the AvSim synthetic roads."""

import cv2
import numpy as np


def _components(mask):
    count, _, stats, _ = cv2.connectedComponentsWithStats(
        np.ascontiguousarray(mask, dtype=np.uint8), connectivity=8
    )
    for index in range(1, count):
        yield tuple(int(value) for value in stats[index])


def read_signal(crop):
    """Read the hue of illuminated regions inside one detected housing."""
    if crop.size == 0:
        return "unknown"
    hue, saturation, value = cv2.split(cv2.cvtColor(crop, cv2.COLOR_BGR2HSV))
    lit = ((saturation >= 95) & (value >= 135)).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(lit, connectivity=8)
    support = {"red": 0, "yellow": 0, "green": 0}
    for index in range(1, count):
        x, y, w, h, area = stats[index]
        if area < 2:
            continue
        region = np.s_[y:y + h, x:x + w]
        histogram = np.bincount(hue[region][labels[region] == index], minlength=180)
        votes = {
            "red": histogram[:10].sum() + histogram[171:].sum(),
            "yellow": histogram[16:40].sum(),
            "green": histogram[40:96].sum(),
        }
        for color, pixels in votes.items():
            support[color] = max(support[color], pixels)
    first, second, _ = sorted(support, key=support.get, reverse=True)
    if support[first] < 2 or support[first] < 1.4 * support[second]:
        return "unknown"
    return first


def read_front_signal(crop):
    """Read the illuminated lens on AvSim's front-facing horizontal stop lights."""
    height, width = crop.shape[:2]
    if height < 2 or width < 1.25 * height:
        return "unknown"
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    if np.mean(hsv[:, :, 2] < 95) < 0.25:
        return "unknown"
    color = read_signal(crop)
    if color == "unknown":
        return color
    h, s, v = cv2.split(hsv)
    colors = {"red": (h < 10) | (h > 170), "yellow": (h >= 16) & (h < 40),
              "green": (h >= 40) & (h < 96)}
    _, columns = np.nonzero(colors[color] & (s >= 95) & (v >= 135))
    position = (np.median(columns) + 0.5) / width
    limits = {"red": (0.0, 0.53), "yellow": (0.22, 0.78), "green": (0.47, 1.0)}
    low, high = limits[color]
    return color if low <= position <= high else "unknown"


def cone_boxes(hsv):
    """Propose striped orange cones, using their pale band as confirmation."""
    height, width = hsv.shape[:2]
    h, s, v = np.moveaxis(hsv, 2, 0)
    orange = (h >= 7) & (h <= 19) & (s >= 100) & (v >= 59)
    pale = (s <= 100) & (v >= 65)
    for x, y, w, box_height, area in _components(orange):
        if not (4 <= w <= 0.13 * width and 3 <= box_height <= 0.16 * height):
            continue
        if y < 0.48 * height or not (0.45 <= box_height / w <= 2.6):
            continue
        if y + 2 * box_height >= 0.975 * height or area < 0.42 * w * box_height:
            continue
        cx = x + w // 2
        expected_band = pale[y + box_height:y + box_height * 2,
                             max(0, cx - w // 2):min(width, cx + w // 2 + 1)]
        if not expected_band.size or expected_band.mean() < 0.47:
            continue
        start = min(height - 1, y + 2 * box_height)
        stop = min(height, y + 3 * box_height + 2)
        foot = orange[start:stop, max(0, cx - w):min(width, cx + w + 1)]
        orange_rows = np.flatnonzero(foot.mean(axis=1) >= 0.3)
        if not len(orange_rows):
            continue
        yield (max(0, cx - w), y, min(width, cx + w), start + int(orange_rows[-1]) + 1)


def school_starts(hsv):
    """Propose a red circular sign above a yellow placard on the right."""
    height, width = hsv.shape[:2]
    h, s, v = np.moveaxis(hsv, 2, 0)
    # Red paint on the example sign is dark in shadow. Select by hue and the
    # surrounding bright sign face, then require a distinct yellow placard.
    red = ((h <= 12) | (h >= 168)) & (s >= 40) & (v >= 23)
    yellow = (h >= 15) & (h <= 43) & (s >= 100) & (v >= 55)
    joined = cv2.morphologyEx(red.astype(np.uint8), cv2.MORPH_CLOSE,
                              np.ones((5, 5), dtype=np.uint8))
    for x, y, w, box_height, area in _components(joined):
        if not (0.54 * width < x < 0.88 * width and 0.26 * height < y < 0.55 * height):
            continue
        if not (7 <= w <= 0.11 * width and 0.75 <= box_height / w <= 1.28):
            continue
        if not (0.13 <= area / (w * box_height) <= 0.68):
            continue
        ring = red[y:y + box_height, x:x + w]
        if ring[box_height // 3:2 * box_height // 3, w // 3:2 * w // 3].mean() > 0.24:
            continue
        x0, x1 = max(0, x - w // 2), min(width, x + w + w // 2)
        y0, y1 = y + box_height, min(height, y + 2 * box_height)
        if yellow[y0:y1, x0:x1].mean() >= 0.23:
            yield x0, y, x1, y1


def vehicle_boxes(hsv):
    """Propose AvSim's orange-red low-poly sedans above the ego hood."""
    height, width = hsv.shape[:2]
    h, s, v = np.moveaxis(hsv, 2, 0)
    body = ((h <= 14) | (h >= 170)) & (s >= 90) & (v >= 120)
    body[:int(0.38 * height), :] = False
    body[int(0.94 * height):, :] = False
    window = (s <= 65) & (v >= 175)
    for x, y, w, box_height, area in _components(body):
        if not (18 <= w <= 0.55 * width and 14 <= box_height <= 0.45 * height):
            continue
        if not (0.55 <= w / box_height <= 2.6):
            continue
        if not (0.35 <= area / (w * box_height) <= 0.92):
            continue
        # Require the bright rear/front windshield to reject flat red school-zone pavement.
        wy0, wy1 = y + int(0.08 * box_height), y + int(0.62 * box_height)
        wx0, wx1 = x + int(0.15 * w), x + int(0.85 * w)
        if wy1 <= wy0 or wx1 <= wx0 or window[wy0:wy1, wx0:wx1].mean() < 0.08:
            continue
        # Include the grey lower bumper so ground-plane distance projection lands near the tires.
        bottom = min(int(0.95 * height), y + box_height + max(2, int(0.18 * box_height)))
        yield x, y, x + w, bottom


def school_zone_pavement_fraction(hsv):
    """Fraction of lower-center road pixels matching AvSim's matte red school-zone pavement."""
    height, width = hsv.shape[:2]
    roi = hsv[int(0.62 * height):int(0.92 * height), int(0.30 * width):int(0.70 * width)]
    if roi.size == 0:
        return 0.0
    h, s, v = np.moveaxis(roi, 2, 0)
    red_pave = ((h <= 10) | (h >= 168)) & (s >= 75) & (v >= 45) & (v <= 175)
    return float(red_pave.mean())
