"""Front-camera OpenCV processing and optional YOLO inference."""

from dataclasses import replace
from math import isfinite
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from .contracts import CameraModel, Detection, Observation
from .perception_geometry import RoadGeometry, crosswalk_distance, ground_to_image, project_ground
from .perception_markers import (
    cone_boxes,
    read_front_signal,
    read_signal,
    school_starts,
    school_zone_pavement_fraction,
    vehicle_boxes,
)
from .vehicle_geometry import VehicleGeometry


CLASS_ALIASES = {
    "person": "person",
    "pedestrian": "person",
    "child": "person",
    "vehicle": "vehicle",
    "car": "vehicle",
    "truck": "vehicle",
    "bus": "vehicle",
    "motorcycle": "vehicle",
    "bicycle": "vehicle",
    "parked_car": "vehicle",
    "cone": "cone",
    "traffic_cone": "cone",
    "construction_cone": "cone",
    "traffic_light": "traffic_light",
    "traffic_signal": "traffic_light",
    "school_zone_start": "school_zone_start",
    "school_zone_end": "school_zone_end",
}


def _canonical_class(label):
    return CLASS_ALIASES.get(str(label).lower().replace("-", "_").replace(" ", "_"))


def _load_yolo(weights):
    path = Path(weights).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"YOLO weights file does not exist: {path}")
    from ultralytics import YOLO
    return YOLO(str(path))


def resize_image(image, width, method, gaussian_sigma=0.0):
    """Resize preserving aspect ratio and allow controlled anti-aliasing tests."""
    if method not in ("linear", "area", "gaussian"):
        raise ValueError(f"Unsupported resize_method: {method}")
    if width <= 0 or gaussian_sigma < 0:
        raise ValueError("Resize width must be positive and Gaussian sigma nonnegative")
    height, current_width = image.shape[:2]
    if current_width == width:
        return image
    scale = width / current_width
    size = (width, max(1, round(height * scale)))
    if scale < 1.0 and method == "gaussian":
        sigma = gaussian_sigma if gaussian_sigma else 0.35 / scale
        image = cv2.GaussianBlur(image, (0, 0), sigmaX=sigma, sigmaY=sigma)
    interpolation = cv2.INTER_AREA if scale < 1.0 and method == "area" else cv2.INTER_LINEAR
    return cv2.resize(image, size, interpolation=interpolation)


def _overlap(a, b):
    width = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return width * height / max(1.0, min(area_a, area_b))


def _nested_lamp(small, housing):
    x, y, right, bottom = small
    left, top, host_right, host_bottom = housing
    width, height = right - x, bottom - y
    host_w, host_h = host_right - left, host_bottom - top
    intersection = max(0, min(right, host_right) - max(x, left)) * max(0, min(bottom, host_bottom) - max(y, top))
    return (host_w >= 1.5 * host_h and width <= 0.65 * host_w and width <= 1.6 * height
            and width * height <= 0.55 * host_w * host_h and intersection >= 0.85 * width * height)


def _signal_housings(lights):
    """Retain a horizontal housing and suppress compact lamp candidates inside it."""
    def area(detection):
        x, y, right, bottom = detection.box
        return (right - x) * (bottom - y)

    retained = []
    for detection in sorted(lights, key=area, reverse=True):
        if not any(_nested_lamp(detection.box, other.box) for other in retained):
            retained.append(detection)
    return [detection for detection in lights if detection in retained]


class Perception:
    def __init__(self, config: dict | None = None, vehicle=None, *, side_cameras=False):
        config = config or {}
        self.resize_method = str(config.get("resize_method", "area"))
        self.resize_width = int(config.get("resize_width", 512))
        self.gaussian_sigma = float(config.get("gaussian_sigma", 0.0))
        self.distance_limit = float(config.get("max_distance_m", 55.0))
        self.lane_width = float(config.get("lane_width_m", 3.25))
        self.stop_fraction = float(config.get("stopline_min_width_fraction", 0.63))
        self.yolo_device = str(config.get("yolo_device", "cpu"))
        self.yolo_imgsz = int(config.get("yolo_imgsz", 640))
        self.yolo_confidence = float(config.get("yolo_confidence", 0.10))
        self.road_missions = bool(config.get("road_missions", False))
        self.person_confidence = float(config.get("person_confidence", self.yolo_confidence))
        self.vehicle_confidence = float(config.get("vehicle_confidence", 0.35))
        self.cone_confidence = float(config.get("cone_confidence", 0.25))
        self._saw_school_pavement = False
        self._school_clear_frames = 0
        self.signal_resize_width = int(config.get("signal_resize_width", self.resize_width))
        self.min_box_long_side_px = config.get("min_box_long_side_px", {})
        self.model = self.person_model = self.signal_model = None
        self.lane_only = bool(config.get("lane_only", False))
        self.depth_only_curbs = config.get("depth_only_curbs") is True

        if self.resize_method not in ("linear", "area", "gaussian"):
            raise ValueError(f"Unsupported resize_method: {self.resize_method}")
        if self.resize_width < 32 or not 0 <= self.gaussian_sigma < float("inf"):
            raise ValueError("Resize width must be at least 32 and Gaussian sigma nonnegative")
        if not 0 < self.yolo_confidence < 1 or self.yolo_imgsz < 32:
            raise ValueError("YOLO confidence must be within (0, 1) and imgsz at least 32")
        if not 1.5 <= self.lane_width <= 5.5 or not 0.4 <= self.stop_fraction <= 1.0:
            raise ValueError("Invalid lane width or stop-line fraction")
        if not isfinite(self.distance_limit) or self.distance_limit <= 0.0:
            raise ValueError("Ground projection distance limit must be finite and positive")
        self.road = RoadGeometry(self.lane_width, self.stop_fraction,
                                 int(config.get("road_white_min_value", 148)),
                                 adaptive_markings=self.lane_only or bool(config.get("adaptive_markings", False)),
                                 vehicle=(vehicle or VehicleGeometry()) if self.lane_only else None,
                                 side_cameras=side_cameras, depth_only_curbs=self.depth_only_curbs,
                                 rgb_primary_range_m=config.get("rgb_primary_range_m"))
        self.crosswalk_approach = bool(config.get("crosswalk_approach", False))
        self.read_signal = read_front_signal if config.get("horizontal_signal_housing", False) else read_signal

        weights = str(config.get("yolo_weights", "") or "").strip()
        if self.road_missions:
            self.person_model = _load_yolo(config["person_yolo_weights"])
            self.signal_model = _load_yolo(config["signal_yolo_weights"])
            for model, kind in ((self.person_model, "person"), (self.signal_model, "traffic_light")):
                if model.task != "detect" or kind not in {_canonical_class(n) for n in model.names.values()}:
                    raise ValueError(f"Expected YOLO detector for {kind}")
            if not self.yolo_confidence <= self.person_confidence <= 1 or self.signal_resize_width < 32:
                raise ValueError("Invalid mission detection threshold or signal image width")
        elif weights and not self.lane_only:
            self.model = _load_yolo(weights)

    def _large_enough(self, kind, box, working):
        """Measure the visible float box on the dataset's 640 x 480 reference frame."""
        minimum = self.min_box_long_side_px.get(kind, 0)
        if not minimum:
            return True
        height, width = working.shape[:2]
        left, top, right, bottom = box
        visible_width = min(width, right) - max(0, left)
        visible_height = min(height, bottom) - max(0, top)
        if visible_width <= 0 or visible_height <= 0:
            return False
        return max(visible_width * 640 / width, visible_height * 480 / height) >= minimum

    @staticmethod
    def _native_box(box, working, camera):
        scale_x, scale_y = camera.width / working.shape[1], camera.height / working.shape[0]
        x0, y0, x1, y1 = box
        return (
            int(np.clip(round(x0 * scale_x), 0, camera.width - 1)),
            int(np.clip(round(y0 * scale_y), 0, camera.height - 1)),
            int(np.clip(round(x1 * scale_x), 0, camera.width)),
            int(np.clip(round(y1 * scale_y), 0, camera.height)),
        )

    def _detection(self, kind, confidence, box, camera, color=None):
        x0, _, x1, v = box
        # A truncated object box or elevated marker has no reliable contact pixel.
        point = None
        if kind in ("person", "vehicle", "cone") and v < camera.height * 0.975:
            point = project_ground(camera, (x0 + x1) * 0.5, v, self.distance_limit)
        x, y = point if point is not None else (None, None)
        return Detection(kind, float(confidence), x, y, box, color)

    def _model_detections(self, work, camera):
        return self._predict_detections(self.model, work, camera) if self.model is not None else []

    def _mission_detections(self, work, bgr, camera):
        objects = self._predict_detections(self.person_model, work, camera)
        signal_work = resize_image(bgr, self.signal_resize_width, self.resize_method, self.gaussian_sigma)
        lights = self._predict_detections(self.signal_model, signal_work, camera)
        kept = []
        for d in objects:
            if d.kind == "person" and d.confidence >= self.person_confidence:
                kept.append(d)
            elif d.kind == "vehicle" and d.confidence >= self.vehicle_confidence:
                kept.append(d)
            elif d.kind == "cone" and d.confidence >= self.cone_confidence:
                kept.append(d)
        return kept + _signal_housings([d for d in lights if d.kind == "traffic_light"])

    def _predict_detections(self, model, work, camera):
        prediction = model.predict(work, conf=self.yolo_confidence, device=self.yolo_device,
                                   imgsz=self.yolo_imgsz, verbose=False, max_det=75)[0]
        if prediction.boxes is None or not len(prediction.boxes):
            return []
        boxes = prediction.boxes.xyxy.cpu().numpy()
        scores = prediction.boxes.conf.cpu().numpy()
        classes = prediction.boxes.cls.cpu().numpy()
        detections = []
        for raw_box, score, cls in zip(boxes, scores, classes):
            kind = _canonical_class(prediction.names[int(cls)])
            if kind is None or not self._large_enough(kind, raw_box, work):
                continue
            box = self._native_box(raw_box, work, camera)
            x0, y0, x1, y1 = box
            if x0 >= x1 or y0 >= y1:
                continue
            detections.append(self._detection(kind, score, box, camera))
        return detections

    def _append_candidate(self, detections, kind, confidence, proposal, work, camera, color=None):
        box = self._native_box(proposal, work, camera)
        if any(d.kind == kind and _overlap(d.box, box) >= 0.55 for d in detections):
            return
        detections.append(self._detection(kind, confidence, box, camera, color))

    def _choose_signal(self, detections, camera, lane):
        center = camera.cx
        if lane.center:
            target = next((p for p in lane.center if p[0] >= 14.0), lane.center[-1])
            center = float(ground_to_image(camera, *target)[0])
        model_signals = []
        for d in detections:
            if d.kind != "traffic_light" or d.color == "unknown":
                continue
            left, top, right, bottom = d.box
            offset = abs((left + right) * 0.5 - center)
            if offset < 0.28 * camera.width:
                score = (right - left) * (bottom - top) * d.confidence
                model_signals.append((score / (1 + offset / (0.13 * camera.width)), d.color))
        if not model_signals:
            return "unknown"
        model_signals.sort(reverse=True)
        score, color = model_signals[0]
        rival = next((size for size, other in model_signals if other != color), 0)
        return color if score >= 1.4 * rival else "unknown"

    def _occlusion(self, detections, lane):
        if not lane.center:
            return False
        lane_x, lane_y = np.array(lane.center).T
        for d in detections:
            if not (d.kind == "vehicle" and d.confidence >= 0.35 and d.x_m is not None):
                continue
            if not 3.5 <= d.x_m <= 24.0:
                continue
            lateral = d.y_m - np.interp(d.x_m, lane_x, lane_y)
            if -0.5 * self.lane_width - 2.0 <= lateral <= -0.34 * self.lane_width:
                return True
        return False

    def process(self, bgr: np.ndarray, stamp: float,
                camera: CameraModel) -> tuple[Observation, np.ndarray]:
        observation, overlay, _ = self.process_with_signal_image(bgr, stamp, camera)
        return observation, overlay

    def process_with_signal_image(self, bgr: np.ndarray, stamp: float,
                                  camera: CameraModel, *, side_views=(),
                                  curb_completion=None, depth_curbs=(), rgb_preview_curbs=None
                                  ) -> tuple[Observation, np.ndarray, np.ndarray]:
        if bgr.shape != (camera.height, camera.width, 3) or bgr.dtype != np.uint8:
            raise ValueError("The BGR image must match CameraInfo dimensions and use uint8")
        numeric = (camera.fx, camera.fy, camera.cx, camera.cy,
                   camera.height_m, camera.pitch_rad, camera.camera_x_m)
        if not all(map(isfinite, numeric)) or min(camera.fx, camera.fy, camera.height_m) <= 0:
            raise ValueError("Camera values must be finite, with positive focal lengths and road height")
        start = perf_counter()
        work = resize_image(bgr, self.resize_width, self.resize_method, self.gaussian_sigma)
        hsv = cv2.cvtColor(work, cv2.COLOR_BGR2HSV)
        lane = self.road.extract(hsv, camera, detect_stop=not self.depth_only_curbs and
                                 (self.road_missions or not self.lane_only),
                                 native_image=bgr, side_views=side_views, curb_completion=curb_completion,
                                 depth_curbs=depth_curbs, rgb_preview_curbs=rgb_preview_curbs)
        if self.depth_only_curbs:
            from .course_landmark_observation import observe_stop_line

            stop_x = observe_stop_line(bgr, camera, lane, crosswalk_band_m=self.road.finish_crosswalk)
            if stop_x is not None:
                lane = replace(lane, stop_x=stop_x, stop_source="stop_line")
        if self.lane_only and not self.road_missions:
            overlay = self._overlay(bgr, camera, lane, (), "unknown", None)
            observation = Observation(stamp, lane, (), latency_ms=(perf_counter()-start)*1000.0)
            return observation, overlay, np.zeros_like(bgr)
        detections = (self._mission_detections(work, bgr, camera) if self.road_missions
                      else self._model_detections(work, camera))
        signal_image = np.zeros_like(bgr)
        for i, detection in enumerate(detections):
            if detection.kind == "traffic_light":
                left, top, right, bottom = detection.box
                crop = bgr[top:bottom, left:right]
                detections[i] = replace(detection, color=self.read_signal(crop))
                signal_image[top:bottom, left:right] = crop
        signal = self._choose_signal(detections, camera, lane)
        if self.crosswalk_approach and signal in {"red", "yellow"}:
            crossing = crosswalk_distance(bgr, camera)
            if crossing is not None and (lane.stop_x is None or crossing < lane.stop_x):
                lane = replace(lane, stop_x=crossing)
        if self.road_missions:
            for box in cone_boxes(hsv):
                self._append_candidate(detections, "cone", 0.59, box, work, camera)
            for box in vehicle_boxes(hsv):
                self._append_candidate(detections, "vehicle", 0.72, box, work, camera)
            for box in school_starts(hsv):
                self._append_candidate(detections, "school_zone_start", 0.74, box, work, camera)
            signs = [d.kind.removeprefix("school_zone_") for d in detections
                     if d.kind in ("school_zone_start", "school_zone_end") and d.confidence >= 0.60]
            school_sign = signs[0] if signs and signs.count(signs[0]) == len(signs) else None
            red_pave = school_zone_pavement_fraction(hsv)
            if red_pave >= 0.06:
                self._saw_school_pavement = True
                self._school_clear_frames = 0
                if school_sign is None:
                    school_sign = "start"
            elif self._saw_school_pavement and red_pave < 0.015 and school_sign != "start":
                self._school_clear_frames += 1
                if self._school_clear_frames >= 8:
                    school_sign = "end"
                    self._saw_school_pavement = False
                    self._school_clear_frames = 0
            else:
                self._school_clear_frames = 0
            observation = Observation(stamp, lane, tuple(detections), signal, school_sign,
                                      latency_ms=(perf_counter() - start) * 1000.0)
            return observation, bgr, signal_image
        for box in cone_boxes(hsv):
            self._append_candidate(detections, "cone", 0.59, box, work, camera)
        for box in school_starts(hsv):
            self._append_candidate(detections, "school_zone_start", 0.74, box, work, camera)
        signs = [d.kind.removeprefix("school_zone_") for d in detections
                 if d.kind in ("school_zone_start", "school_zone_end") and d.confidence >= 0.60]
        school_sign = signs[0] if signs and signs.count(signs[0]) == len(signs) else None
        occluded = self._occlusion(detections, lane)
        overlay = self._overlay(bgr, camera, lane, detections, signal, school_sign)
        return Observation(stamp, lane, tuple(detections), signal, school_sign, occluded,
                           (perf_counter() - start) * 1000.0), overlay, signal_image

    def driver_overlay(self, image, camera, observation, plan):
        """Render current relevant people from the same capture-time planner decisions."""
        if plan.stamp != observation.stamp:
            raise ValueError("Driver overlay needs a plan for the same observation")
        visible = {d.detection_index: d.state for d in plan.pedestrians
                   if d.action != "ignore" and d.detection_index is not None}
        return self._overlay(image, camera, observation.lane, observation.detections,
                             observation.signal, observation.school_sign, visible)

    def _overlay(self, image, camera, lane, detections, signal, school_sign, visible_people=None):
        overlay = image.copy()
        for points, color in ((lane.left, (20, 220, 255)), (lane.right, (255, 225, 20)),
                              (lane.center, (90, 255, 90))):
            if len(points) < 2:
                continue
            xs, ys = np.array(points).T
            u, v = ground_to_image(camera, xs, ys)
            pixels = np.rint(np.column_stack((u, v))).astype(np.int32)
            cv2.polylines(overlay, [pixels], False, color, 2, cv2.LINE_AA)
        if lane.stop_x is not None and lane.center:
            xs, ys = np.array(lane.center).T
            center = np.interp(lane.stop_x, xs, ys)
            u, v = ground_to_image(camera, [lane.stop_x, lane.stop_x],
                                  [center + self.lane_width * 0.5, center - self.lane_width * 0.5])
            cv2.line(overlay, (round(u[0]), round(v[0])), (round(u[1]), round(v[1])),
                     (0, 165, 255), 2, cv2.LINE_AA)
        for index, detection in enumerate(detections):
            if detection.kind == "person" and visible_people is not None and index not in visible_people:
                continue
            left, top, right, bottom = detection.box
            color = (20, 180, 255) if detection.confidence >= 0.35 else (170, 170, 170)
            cv2.rectangle(overlay, (left, top), (right, bottom), color, 2)
            distance = f" {detection.x_m:.1f}m" if detection.x_m is not None else ""
            label = f"{detection.kind} {detection.confidence:.2f}{distance}"
            if detection.kind == "traffic_light" and detection.color:
                label += f" {detection.color}"
            if detection.kind == "person" and visible_people is not None:
                label += f" {visible_people[index]}"
            cv2.putText(overlay, label, (left, max(15, top - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA)
        model = "YOLO+OpenCV" if self.model is not None else "OpenCV"
        line = (f"Lane markings | lane {lane.confidence:.2f}" if self.lane_only else
                f"{model} | {self.resize_method} | signal {signal} | lane {lane.confidence:.2f}")
        if self.road_missions:
            line = f"YOLO | signal {signal} | lane {lane.confidence:.2f}"
        if school_sign:
            line += f" | school {school_sign}"
        cv2.rectangle(overlay, (0, 0), (overlay.shape[1] - 1, 24), (25, 25, 25), -1)
        cv2.putText(overlay, line, (8, 17), cv2.FONT_HERSHEY_SIMPLEX,
                    0.48, (255, 255, 255), 1, cv2.LINE_AA)
        return overlay
