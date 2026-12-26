"""YOLOv8 vehicle detection wrapper with CUDA auto-detection and OpenCV overlays."""

from __future__ import annotations

import logging
import shutil
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

from config import Config

logger = logging.getLogger(__name__)

# BGR color palette per vehicle category
CLASS_COLORS_BGR: dict[str, tuple[int, int, int]] = {
    "car": (246, 130, 59),        # Blue accent
    "motorcycle": (11, 158, 245), # Amber
    "bus": (129, 185, 16),        # Emerald/teal
    "truck": (94, 63, 244),       # Rose/coral
}


@dataclass
class Detection:
    """Single detected vehicle bounding box."""

    class_id: int
    class_name: str
    confidence: float
    bbox: tuple[float, float, float, float]
    track_id: Optional[int] = None
    direction: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "class_id": self.class_id,
            "class_name": self.class_name,
            "confidence": round(float(self.confidence), 4),
            "bbox": [round(float(c), 1) for c in self.bbox],
            "track_id": self.track_id,
            "direction": self.direction,
        }


def resolve_device(preference: str = "auto") -> str:
    """Determine best execution device ('cuda' or 'cpu') safely."""
    pref = (preference or "auto").lower().strip()
    if pref == "cpu":
        return "cpu"
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if pref == "cuda":
            logger.warning("CUDA requested but unavailable; falling back to CPU.")
        return "cpu"
    except Exception:
        return "cpu"


class VehicleDetector:
    """Thread-safe lazy-loading YOLOv8 detector for traffic vehicles.

    Filters COCO predictions to cars, motorcycles, buses, and trucks only.
    Never fabricates detection results if weights or dependencies are missing.
    """

    def __init__(
        self,
        model_path: Optional[Path | str] = None,
        confidence_threshold: float = Config.DEFAULT_CONFIDENCE_THRESHOLD,
        iou_threshold: float = Config.DEFAULT_IOU_THRESHOLD,
        device_preference: str = Config.DEVICE_PREFERENCE,
        auto_download: bool = Config.AUTO_DOWNLOAD_MODEL,
        vehicle_classes: Optional[dict[int, str]] = None,
        model_instance: Any = None,
    ) -> None:
        self.model_path = Path(model_path) if model_path else Config.YOLO_MODEL_PATH
        self.confidence_threshold = float(confidence_threshold)
        self.iou_threshold = float(iou_threshold)
        self.device_preference = device_preference
        self.auto_download = auto_download
        self.vehicle_classes = dict(vehicle_classes or Config.VEHICLE_CLASSES)

        self._lock = threading.RLock()
        self._model = model_instance
        self._device = resolve_device(device_preference)
        self._last_error: Optional[str] = None
        self._is_loaded = model_instance is not None
        self._tracking_supported = True

    @property
    def is_loaded(self) -> bool:
        return self._is_loaded and self._model is not None

    @property
    def device(self) -> str:
        return self._device

    @property
    def last_error(self) -> Optional[str]:
        return self._last_error

    def update_thresholds(
        self,
        confidence_threshold: Optional[float] = None,
        iou_threshold: Optional[float] = None,
    ) -> None:
        """Update detection confidence/IoU thresholds at runtime."""
        with self._lock:
            if confidence_threshold is not None:
                self.confidence_threshold = max(0.05, min(0.95, float(confidence_threshold)))
            if iou_threshold is not None:
                self.iou_threshold = max(0.1, min(0.95, float(iou_threshold)))

    def load_model(self) -> bool:
        """Load YOLOv8 model weights lazily once, downloading if configured."""
        with self._lock:
            if self._model is not None:
                self._is_loaded = True
                return True

            self._device = resolve_device(self.device_preference)
            self.model_path.parent.mkdir(parents=True, exist_ok=True)

            try:
                from ultralytics import YOLO
            except ImportError as exc:
                self._last_error = (
                    "ultralytics package is not installed. Run "
                    "`python -m pip install -r requirements.txt`."
                )
                logger.error("Failed to import ultralytics: %s", exc)
                self._is_loaded = False
                return False

            if not self.model_path.exists():
                if not self.auto_download:
                    self._last_error = (
                        f"Model weights not found at {self.model_path} and "
                        "auto-download is disabled."
                    )
                    logger.warning(self._last_error)
                    self._is_loaded = False
                    return False

                logger.info(
                    "Downloading pretrained %s into %s ...",
                    self.model_path.name,
                    self.model_path,
                )
                try:
                    # Ultralytics downloads into CWD or the passed path
                    downloaded = YOLO(str(self.model_path))
                    # Ensure weights sit inside models/ even if downloaded to CWD
                    cwd_weights = Path(self.model_path.name)
                    if not self.model_path.exists() and cwd_weights.exists():
                        shutil.move(str(cwd_weights), str(self.model_path))
                        downloaded = YOLO(str(self.model_path))
                    self._model = downloaded
                    self._is_loaded = True
                    self._last_error = None
                    logger.info("YOLOv8 model ready on device=%s", self._device)
                    return True
                except Exception as exc:
                    self._last_error = (
                        f"Unable to download YOLOv8 weights ({self.model_path.name}): {exc}"
                    )
                    logger.error(self._last_error)
                    self._is_loaded = False
                    return False

            try:
                self._model = YOLO(str(self.model_path))
                self._is_loaded = True
                self._last_error = None
                logger.info("Loaded YOLOv8 weights from %s on %s", self.model_path, self._device)
                return True
            except Exception as exc:
                self._last_error = f"Failed to load YOLOv8 model from {self.model_path}: {exc}"
                logger.error(self._last_error)
                self._is_loaded = False
                return False

    def _parse_results(self, results: Any) -> list[Detection]:
        """Extract filtered vehicle Detection objects from Ultralytics output."""
        detections: list[Detection] = []
        if not results:
            return detections

        result = results[0] if isinstance(results, (list, tuple)) else results
        boxes = getattr(result, "boxes", None)
        if boxes is None or len(boxes) == 0:
            return detections

        xyxy_arr = boxes.xyxy.cpu().numpy() if hasattr(boxes.xyxy, "cpu") else np.asarray(boxes.xyxy)
        conf_arr = boxes.conf.cpu().numpy() if hasattr(boxes.conf, "cpu") else np.asarray(boxes.conf)
        cls_arr = boxes.cls.cpu().numpy() if hasattr(boxes.cls, "cpu") else np.asarray(boxes.cls)

        ids_obj = getattr(boxes, "id", None)
        ids_arr = None
        if ids_obj is not None:
            ids_arr = ids_obj.cpu().numpy() if hasattr(ids_obj, "cpu") else np.asarray(ids_obj)

        for idx in range(len(xyxy_arr)):
            cls_id = int(cls_arr[idx])
            if cls_id not in self.vehicle_classes:
                continue
            conf = float(conf_arr[idx])
            if conf < self.confidence_threshold:
                continue
            x1, y1, x2, y2 = (float(v) for v in xyxy_arr[idx][:4])
            tid = int(ids_arr[idx]) if ids_arr is not None and idx < len(ids_arr) else None
            detections.append(
                Detection(
                    class_id=cls_id,
                    class_name=self.vehicle_classes[cls_id],
                    confidence=conf,
                    bbox=(x1, y1, x2, y2),
                    track_id=tid,
                )
            )
        return detections

    def detect(self, frame: np.ndarray) -> list[Detection]:
        """Run single-frame vehicle detection without tracking IDs."""
        if frame is None or getattr(frame, "size", 0) == 0:
            return []
        with self._lock:
            if not self.load_model():
                return []
            try:
                results = self._model.predict(
                    source=frame,
                    conf=self.confidence_threshold,
                    iou=self.iou_threshold,
                    classes=list(self.vehicle_classes.keys()),
                    device=self._device,
                    verbose=False,
                )
                return self._parse_results(results)
            except Exception as exc:
                self._last_error = f"Inference error: {exc}"
                logger.exception("YOLOv8 detect() failed")
                return []

    def track(self, frame: np.ndarray, persist: bool = True) -> list[Detection]:
        """Run detection + ByteTrack object tracking on a video frame.

        Falls back to plain `detect()` if the tracker dependency (e.g. lap)
        is unavailable in the environment so our IoU+centroid tracker takes over.
        """
        if frame is None or getattr(frame, "size", 0) == 0:
            return []
        with self._lock:
            if not self.load_model():
                return []
            if not self._tracking_supported:
                return self.detect(frame)
            try:
                results = self._model.track(
                    source=frame,
                    persist=persist,
                    tracker="bytetrack.yaml",
                    conf=self.confidence_threshold,
                    iou=self.iou_threshold,
                    classes=list(self.vehicle_classes.keys()),
                    device=self._device,
                    verbose=False,
                )
                return self._parse_results(results)
            except Exception as exc:
                logger.warning(
                    "Ultralytics ByteTrack unavailable (%s); using built-in IoU tracker.",
                    exc,
                )
                self._tracking_supported = False
                return self.detect(frame)

    def get_status(self) -> dict[str, Any]:
        """Return detector health and hardware configuration."""
        return {
            "model_name": self.model_path.name,
            "model_path": str(self.model_path),
            "weights_present": self.model_path.exists(),
            "is_loaded": self.is_loaded,
            "device": self._device,
            "confidence_threshold": self.confidence_threshold,
            "iou_threshold": self.iou_threshold,
            "bytetrack_enabled": self._tracking_supported,
            "error": self._last_error,
        }

    @staticmethod
    def annotate_frame(
        frame: np.ndarray,
        detections: Sequence[Any],
        lane_polygons: Optional[dict[str, list[tuple[int, int]]]] = None,
        active_direction: Optional[str] = None,
        fps: float = 0.0,
        data_source: str = "yolov8",
        total_count: Optional[int] = None,
    ) -> np.ndarray:
        """Draw bounding boxes, labels, lane ROIs, and HUD overlay on a frame."""
        import cv2

        canvas = frame.copy()
        h, w = canvas.shape[:2]

        # Draw subtle lane ROI polygons
        if lane_polygons:
            overlay = canvas.copy()
            for direction, pts in lane_polygons.items():
                if not pts or len(pts) < 3:
                    continue
                poly = np.array(pts, dtype=np.int32)
                is_active = direction == active_direction
                color = (94, 197, 34) if is_active else (246, 130, 59)
                cv2.fillPoly(overlay, [poly], color)
                cv2.polylines(canvas, [poly], True, color, 2 if is_active else 1)
                cx = int(np.mean(poly[:, 0]))
                cy = max(24, int(np.min(poly[:, 1])) + 22)
                cv2.putText(
                    canvas,
                    direction,
                    (max(6, min(w - 90, cx - 28)), min(h - 10, cy)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (248, 250, 252),
                    2,
                    cv2.LINE_AA,
                )
            cv2.addWeighted(overlay, 0.10, canvas, 0.90, 0, canvas)

        # Draw vehicle bounding boxes and label pills
        for det in detections:
            if isinstance(det, dict):
                x1, y1, x2, y2 = (int(v) for v in det["bbox"])
                cls_name = str(det["class_name"])
                conf = float(det["confidence"])
                tid = det.get("track_id")
                direction = det.get("direction")
            else:
                x1, y1, x2, y2 = (int(v) for v in det.bbox)
                cls_name = str(det.class_name)
                conf = float(det.confidence)
                tid = getattr(det, "track_id", None)
                direction = getattr(det, "direction", None)

            color = CLASS_COLORS_BGR.get(cls_name, (246, 130, 59))
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)

            parts = []
            if tid is not None:
                parts.append(f"#{tid}")
            parts.append(cls_name.capitalize())
            parts.append(f"{conf * 100:.0f}%")
            if direction:
                parts.append(f"[{direction[0]}]")
            label = " ".join(parts)

            (tw, th), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1
            )
            ly = max(th + 8, y1)
            cv2.rectangle(
                canvas, (x1, ly - th - 8), (x1 + tw + 10, ly), color, -1
            )
            cv2.putText(
                canvas,
                label,
                (x1 + 5, ly - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

        # Top HUD bar
        badge_text = (
            "YOLOv8 LIVE DETECTION"
            if data_source == "yolov8"
            else "DEMO SIMULATION - SYNTHETIC TRAFFIC"
        )
        badge_color = (94, 197, 34) if data_source == "yolov8" else (11, 158, 245)
        cv2.rectangle(canvas, (0, 0), (w, 34), (17, 24, 39), -1)
        cv2.circle(canvas, (16, 17), 5, badge_color, -1)
        cv2.putText(
            canvas,
            badge_text,
            (28, 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (241, 245, 249),
            1,
            cv2.LINE_AA,
        )

        visible = len(detections)
        right_text = f"FPS: {fps:4.1f}  |  Active: {visible}"
        if total_count is not None:
            right_text += f"  |  Total: {total_count}"
        (rw, _), _ = cv2.getTextSize(right_text, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
        cv2.putText(
            canvas,
            right_text,
            (max(260, w - rw - 14), 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (203, 213, 225),
            1,
            cv2.LINE_AA,
        )
        return canvas
