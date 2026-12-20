"""Render a front observation, preserving RGB-only replays without inventing depth."""

import cv2
import numpy as np
from vision_lab.contracts import CameraModel
from vision_lab.perception_geometry import ground_to_image, suggest_rgb_curbs

WINDOW = "AvSim | Front RGB - curb and centerline"
CYAN = (255, 228, 0)  # OpenCV BGR
YELLOW = (0, 232, 255)


def detect(rgb, intrinsics):
    height, width = rgb.shape[:2]
    cam = CameraModel(*intrinsics, width, height, 1.525, np.deg2rad(5.0), 1.4)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    road = cv2.cvtColor(bgr[230:464], cv2.COLOR_BGR2HSV)
    yellow = cv2.inRange(road, (15, 83, 98), (39, 255, 255))
    # Remove dots and horizontal fragments. Do not fill gaps across junctions.
    _, ids, stats, _ = cv2.connectedComponentsWithStats(yellow)
    keep = (stats[:, 4] >= 10) & (stats[:, 3] >= 5)
    keep[0] = False
    center = np.zeros((height, width), np.uint8)
    center[230:464] = keep[ids].astype(np.uint8) * 255
    points = suggest_rgb_curbs(bgr, cam, far_m=17.0)
    # Keep only road-side support in front of the bonnet, in the current FOV.
    u, v = ground_to_image(cam, *points.T)
    valid = (
        (u >= 2) & (u < width - 2) & (v >= 230) & (v < 464) & (abs(points[:, 1]) < 8)
    )
    # Reject railings, grass and shadows far from connected road pixels.
    b, g, r = [c.astype(np.int16) for c in cv2.split(bgr)]
    dark = ((b >= r + 3) & (b >= g) & (b < 165) & (b >= 32) & (r > 20)).astype(np.uint8)
    dark[:228] = 0
    dark[464:] = 0
    dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((5, 13), np.uint8))
    _, seg, areas, _ = cv2.connectedComponentsWithStats(dark)
    road_id = (areas[:, 4] > 730) & (areas[:, 1] + areas[:, 3] >= 350)
    road_id[0] = False
    contact = cv2.dilate(road_id[seg].astype(np.uint8), np.ones((9, 11), np.uint8))
    valid &= (
        contact[
            np.clip(np.rint(v).astype(int), 0, height - 1),
            np.clip(np.rint(u).astype(int), 0, width - 1),
        ]
        > 0
    )
    xy = points[valid]
    px = np.rint(np.c_[u[valid], v[valid]]).astype("int32")
    return bgr, center, xy, px


def overlay(rgb, intrinsics, speed, station, replay=False, depth=None):
    if depth is None:
        frame, center, curbs, pix = detect(rgb, intrinsics)
    else:
        frame = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        center = depth["front_yellow"]
        curbs, pix = depth["front_candidates"], depth["front_candidates_uv"]
    thick = cv2.dilate(center, np.ones((3, 3), np.uint8)) > 0
    border = cv2.dilate(center, np.ones((7, 7), np.uint8)) > 0
    frame[border] //= 3
    frame[thick] = YELLOW
    layers = [(pix, CYAN, 2)]
    if depth is not None:
        layers += [(depth["front_pending_uv"], (0, 137, 255), 3),
                   (depth["front_confirmed_uv"], (73, 255, 48), 4)]
    for points, colour, radius in layers:
        for x, y in np.rint(points):
            if 0 <= x < 640 and 0 <= y < 480:
                xy = int(x), int(y)
                cv2.circle(frame, xy, radius+1, (60, 36, 8), -1, cv2.LINE_AA)
                cv2.circle(frame, xy, radius, colour, -1, cv2.LINE_AA)
    frame[:36] = frame[:36] // 5 + np.array([23, 16, 9], dtype=np.uint8)

    def label(text, x, y, color):
        cv2.putText(
            frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA
        )

    if depth is None:
        label(("REPLAY" if replay else "LIVE") + "  /  RGB", 12, 23, (241, 249, 255))
        label("CURB" if len(curbs) else "CURB --", 172, 23, CYAN)
        label("CENTER" if center.any() else "CENTER --", 269, 23, YELLOW)
    else:
        label(f"RGB {len(pix)}", 9, 23, CYAN)
        label(f"DEPTH {len(layers[2][0])}", 98, 23, layers[2][1])
        label(f"WAIT {len(layers[1][0])}", 215, 23, layers[1][1])
        label("CENTER" if center.any() else "--", 310, 23, YELLOW)
        label("REPLAY" if replay else "LIVE", 282, 55, (255, 255, 255))
    label(f"{speed * 3.6:.1f} km/h   {station:.1f} m", 402, 23, (236, 250, 255))
    return frame, curbs, int(np.count_nonzero(center))
