"""Background video, webcam, image, and demo stream processing."""

from __future__ import annotations

import logging
import threading
import time
from pathlib import Path
from typing import Any, Callable, Optional

import cv2
import numpy as np

from config import Config
from detection.vehicle_detector import VehicleDetector
from detection.vehicle_tracker import VehicleTracker
from traffic.lane_manager import LaneManager

logger = logging.getLogger(__name__)


def _create_status_frame(
    title: str,
    subtitle: str = "",
    width: int = 960,
    height: int = 540,
    accent_bgr: tuple[int, int, int] = (246, 130, 59),
) -> np.ndarray:
    """Render an informative dark-themed diagnostic frame."""
    frame = np.full((height, width, 3), (32, 17, 11), dtype=np.uint8)
    # Subtle grid
    for x in range(0, width, 48):
        cv2.line(frame, (x, 0), (x, height), (42, 26, 18), 1)
    for y in range(0, height, 48):
        cv2.line(frame, (0, y), (width, y), (42, 26, 18), 1)

    cv2.rectangle(frame, (40, height // 2 - 75), (width - 40, height // 2 + 75), (39, 24, 17), -1)
    cv2.rectangle(frame, (40, height // 2 - 75), (width - 40, height // 2 + 75), accent_bgr, 2)

    (tw, _), _ = cv2.getTextSize(title, cv2.FONT_HERSHEY_SIMPLEX, 0.85, 2)
    cv2.putText(
        frame,
        title,
        (max(60, (width - tw) // 2), height // 2 - 12),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.85,
        (248, 250, 252),
        2,
        cv2.LINE_AA,
    )
    if subtitle:
        lines = [subtitle[i : i + 72] for i in range(0, len(subtitle), 72)][:3]
        for idx, line in enumerate(lines):
            (sw, _), _ = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)
            cv2.putText(
                frame,
                line,
                (max(60, (width - sw) // 2), height // 2 + 24 + idx * 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (180, 198, 220),
                1,
                cv2.LINE_AA,
            )
    return frame


def encode_jpeg(frame: np.ndarray, quality: int = 80) -> bytes:
    """Encode a BGR OpenCV frame into JPEG bytes."""
    ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        return b""
    return buf.tobytes()


class VideoProcessor:
    """Runs frame acquisition, YOLOv8 inference, tracking, and demo rendering.

    Guarantees clean OpenCV resource release on stop, error, or webcam drop.
    """

    def __init__(
        self,
        detector: VehicleDetector,
        tracker: VehicleTracker,
        lane_manager: LaneManager,
        simulator: Any = None,
        on_frame_update: Optional[Callable[[dict[str, Any]], None]] = None,
        get_signal_states: Optional[Callable[[], dict[str, str]]] = None,
        get_active_direction: Optional[Callable[[], Optional[str]]] = None,
    ) -> None:
        self.detector = detector
        self.tracker = tracker
        self.lane_manager = lane_manager
        self.simulator = simulator
        self.on_frame_update = on_frame_update
        self.get_signal_states = get_signal_states
        self.get_active_direction = get_active_direction

        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

        self._mode: str = "idle"  # idle | demo | video | webcam
        self._data_source: str = "simulation"  # simulation | yolov8
        self._source_label: str = "Standby"
        self._running: bool = False
        self._last_error: Optional[str] = None
        self._fps: float = 0.0
        self._processed_frames: int = 0
        self._latest_jpeg: bytes = encode_jpeg(
            _create_status_frame(
                "SMART TRAFFIC MONITOR READY",
                "Start Demo Simulation, Upload a Traffic Video/Image, or Connect a Webcam.",
            )
        )
        self._last_detections: list[dict[str, Any]] = []

    @property
    def is_running(self) -> bool:
        with self._lock:
            return self._running

    @property
    def mode(self) -> str:
        with self._lock:
            return self._mode

    @property
    def data_source(self) -> str:
        with self._lock:
            return self._data_source

    def get_status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "running": self._running,
                "mode": self._mode,
                "data_source": self._data_source,
                "source_label": self._source_label,
                "fps": round(self._fps, 1),
                "processed_frames": self._processed_frames,
                "error": self._last_error,
                "active_detections_count": len(self._last_detections),
            }

    def get_latest_detections(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._last_detections)

    def get_latest_frame_jpeg(self) -> bytes:
        with self._lock:
            return self._latest_jpeg

    def stop(self, timeout: float = 3.0) -> None:
        """Stop the active background stream and join cleanly."""
        self._stop_event.set()
        thread = self._thread
        if thread and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=timeout)
        with self._lock:
            self._running = False
            self._mode = "idle"
            self._source_label = "Stopped"
            self._fps = 0.0
            self._thread = None

    def start_demo(self) -> None:
        """Start the synthetic four-way intersection simulation stream."""
        self.stop()
        if self.simulator is None:
            raise RuntimeError("Demo simulator is not configured.")
        self.tracker.reset()
        self.simulator.reset()
        self._stop_event.clear()
        with self._lock:
            self._running = True
            self._mode = "demo"
            self._data_source = "simulation"
            self._source_label = "Demo Simulation (Synthetic 4-Way Intersection)"
            self._last_error = None
            self._processed_frames = 0
            self._fps = 0.0
            self._thread = threading.Thread(
                target=self._run_demo_loop, name="DemoStreamThread", daemon=True
            )
            self._thread.start()

    def start_video(self, video_path: Path | str, loop: bool = True) -> None:
        """Start background YOLOv8 inference on an uploaded traffic video."""
        path = Path(video_path)
        if not path.exists() or not path.is_file():
            raise FileNotFoundError(f"Video file not found: {path}")

        self.stop()
        self.tracker.reset()
        self._stop_event.clear()
        with self._lock:
            self._running = True
            self._mode = "video"
            self._data_source = "yolov8"
            self._source_label = f"Video: {path.name}"
            self._last_error = None
            self._processed_frames = 0
            self._fps = 0.0
            self._thread = threading.Thread(
                target=self._run_capture_loop,
                args=(str(path), False, loop),
                name="VideoInferenceThread",
                daemon=True,
            )
            self._thread.start()

    def start_webcam(self, camera_index: int = 0) -> None:
        """Start background YOLOv8 inference on a local webcam."""
        self.stop()
        self.tracker.reset()
        self._stop_event.clear()
        with self._lock:
            self._running = True
            self._mode = "webcam"
            self._data_source = "yolov8"
            self._source_label = f"Webcam #{camera_index}"
            self._last_error = None
            self._processed_frames = 0
            self._fps = 0.0
            self._thread = threading.Thread(
                target=self._run_capture_loop,
                args=(int(camera_index), True, False),
                name="WebcamInferenceThread",
                daemon=True,
            )
            self._thread.start()

    def process_image(
        self, image_path: Path | str, output_path: Path | str
    ) -> dict[str, Any]:
        """Run YOLOv8 detection on a single uploaded image and save annotated copy."""
        img_path = Path(image_path)
        out_path = Path(output_path)
        frame = cv2.imread(str(img_path))
        if frame is None:
            raise ValueError("Invalid or unreadable image file.")

        start = time.perf_counter()
        loaded = self.detector.load_model()
        if not loaded:
            err = self.detector.last_error or "YOLOv8 model could not be loaded."
            raise RuntimeError(err)

        detections = self.detector.detect(frame)
        h, w = frame.shape[:2]
        direction_counts = {d: 0 for d in Config.DIRECTIONS}
        category_counts = {name: 0 for name in Config.VEHICLE_CLASSES.values()}
        det_dicts: list[dict[str, Any]] = []

        for det in detections:
            anchor = ((det.bbox[0] + det.bbox[2]) / 2.0, det.bbox[3])
            direction = self.lane_manager.assign_direction(anchor[0], anchor[1], w, h)
            det.direction = direction
            if direction in direction_counts:
                direction_counts[direction] += 1
            if det.class_name in category_counts:
                category_counts[det.class_name] += 1
            det_dicts.append(det.to_dict())

        elapsed = max(1e-4, time.perf_counter() - start)
        fps = 1.0 / elapsed
        lane_polys = self.lane_manager.get_pixel_polygons(w, h)
        active_dir = self.get_active_direction() if self.get_active_direction else None
        annotated = self.detector.annotate_frame(
            frame,
            det_dicts,
            lane_polygons=lane_polys,
            active_direction=active_dir,
            fps=fps,
            data_source="yolov8",
            total_count=len(det_dicts),
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_path), annotated)

        with self._lock:
            self._latest_jpeg = encode_jpeg(annotated, quality=85)
            self._last_detections = det_dicts
            self._processed_frames += 1
            self._fps = fps
            self._data_source = "yolov8"
            self._source_label = f"Image: {img_path.name}"
            self._last_error = None

        payload = {
            "mode": "image",
            "data_source": "yolov8",
            "total_vehicles": len(det_dicts),
            "category_counts": category_counts,
            "direction_counts": direction_counts,
            "detections": det_dicts,
            "fps": round(fps, 1),
            "inference_ms": round(elapsed * 1000.0, 1),
            "image_size": {"width": w, "height": h},
            "output_filename": out_path.name,
            "device": self.detector.device,
        }
        if self.on_frame_update:
            self.on_frame_update(
                {
                    "data_source": "yolov8",
                    "mode": "image",
                    "active_direction_counts": direction_counts,
                    "category_counts": category_counts,
                    "total_detected": len(det_dicts),
                    "currently_tracked": len(det_dicts),
                    "waiting_counts": direction_counts,
                    "detections": det_dicts,
                    "fps": fps,
                    "processed_frames": self._processed_frames,
                }
            )
        return payload

    def _run_demo_loop(self) -> None:
        """Step the synthetic four-way intersection simulation at ~15 FPS."""
        target_dt = 1.0 / 15.0
        last_time = time.perf_counter()
        fps_smooth = 15.0
        try:
            while not self._stop_event.is_set():
                loop_start = time.perf_counter()
                dt = max(0.01, min(0.15, loop_start - last_time))
                last_time = loop_start

                signal_states = (
                    self.get_signal_states()
                    if self.get_signal_states
                    else {d: "RED" for d in Config.DIRECTIONS}
                )
                active_dir = (
                    self.get_active_direction() if self.get_active_direction else None
                )
                frame, detections, waiting_counts = self.simulator.step(
                    dt=dt, signal_states=signal_states
                )

                h, w = frame.shape[:2]
                dir_assignments = []
                for det in detections:
                    dir_assignments.append(det.get("direction"))

                tracked = self.tracker.update(detections, dir_assignments)
                summary = self.tracker.get_summary()

                # Recompute smoothed FPS
                elapsed = max(1e-4, time.perf_counter() - loop_start)
                inst_fps = min(60.0, 1.0 / max(elapsed, target_dt))
                fps_smooth = 0.85 * fps_smooth + 0.15 * inst_fps

                det_dicts = [v.to_dict() for v in tracked]
                jpeg = encode_jpeg(frame, quality=80)
                with self._lock:
                    self._latest_jpeg = jpeg
                    self._last_detections = det_dicts
                    self._processed_frames += 1
                    self._fps = fps_smooth
                    processed = self._processed_frames

                if self.on_frame_update:
                    self.on_frame_update(
                        {
                            "data_source": "simulation",
                            "mode": "demo",
                            "active_direction_counts": summary["active_direction_counts"],
                            "category_counts": summary["category_counts"],
                            "direction_counts": summary["direction_counts"],
                            "active_category_counts": summary["active_category_counts"],
                            "total_detected": summary["total_detected"],
                            "currently_tracked": summary["currently_tracked"],
                            "waiting_counts": waiting_counts,
                            "detections": det_dicts,
                            "fps": fps_smooth,
                            "processed_frames": processed,
                            "active_direction": active_dir,
                        }
                    )

                sleep_for = target_dt - (time.perf_counter() - loop_start)
                if sleep_for > 0:
                    self._stop_event.wait(sleep_for)
        except Exception as exc:
            logger.exception("Demo simulation loop failed")
            with self._lock:
                self._last_error = str(exc)
                self._running = False
                self._mode = "idle"

    def _run_capture_loop(
        self, source: str | int, is_webcam: bool, loop_video: bool
    ) -> None:
        """Process live webcam or uploaded video frames using YOLOv8."""
        cap: Optional[cv2.VideoCapture] = None
        fps_smooth = 0.0
        consecutive_failures = 0

        try:
            # Attempt model load before processing frames
            if not self.detector.load_model():
                err = self.detector.last_error or "YOLOv8 model unavailable."
                with self._lock:
                    self._last_error = err
                    self._latest_jpeg = encode_jpeg(
                        _create_status_frame(
                            "YOLOv8 MODEL UNAVAILABLE",
                            err,
                            accent_bgr=(68, 68, 239),
                        )
                    )
                    self._running = False
                    self._mode = "idle"
                return

            cap = cv2.VideoCapture(source)
            if not cap.isOpened():
                err = (
                    f"Unable to open webcam #{source}. Verify camera connection and permissions."
                    if is_webcam
                    else f"Unable to open video file: {source}."
                )
                logger.error(err)
                with self._lock:
                    self._last_error = err
                    self._latest_jpeg = encode_jpeg(
                        _create_status_frame(
                            "CAMERA / VIDEO ERROR",
                            err,
                            accent_bgr=(68, 68, 239),
                        )
                    )
                    self._running = False
                    self._mode = "idle"
                return

            source_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
            if source_fps <= 1 or source_fps > 120:
                source_fps = 25.0
            min_frame_dt = 1.0 / min(30.0, source_fps)

            while not self._stop_event.is_set():
                loop_start = time.perf_counter()
                ret, frame = cap.read()
                if not ret or frame is None:
                    if not is_webcam and loop_video:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        consecutive_failures += 1
                        if consecutive_failures > 5:
                            raise RuntimeError("Failed to read frames while looping video.")
                        continue
                    consecutive_failures += 1
                    if is_webcam and consecutive_failures < 10:
                        self._stop_event.wait(0.1)
                        continue
                    msg = (
                        "Webcam disconnected."
                        if is_webcam
                        else "End of video reached."
                    )
                    with self._lock:
                        self._last_error = msg if is_webcam else None
                        self._latest_jpeg = encode_jpeg(
                            _create_status_frame(
                                msg.upper(),
                                "Upload another video, restart webcam, or switch to Demo Mode.",
                                accent_bgr=(68, 68, 239) if is_webcam else (246, 130, 59),
                            )
                        )
                    break

                consecutive_failures = 0
                h, w = frame.shape[:2]
                # Resize oversized inputs for responsive CPU inference
                if w > 960:
                    scale = 960.0 / w
                    frame = cv2.resize(frame, (960, int(h * scale)))
                    h, w = frame.shape[:2]

                detections = self.detector.track(frame, persist=True)
                det_dicts = [d.to_dict() for d in detections]
                dir_assignments: list[Optional[str]] = []
                for det in det_dicts:
                    x1, y1, x2, y2 = det["bbox"]
                    direction = self.lane_manager.assign_direction(
                        (x1 + x2) / 2.0, y2, w, h
                    )
                    det["direction"] = direction
                    dir_assignments.append(direction)

                tracked = self.tracker.update(det_dicts, dir_assignments)
                summary = self.tracker.get_summary()

                elapsed = max(1e-4, time.perf_counter() - loop_start)
                inst_fps = 1.0 / elapsed
                fps_smooth = inst_fps if fps_smooth == 0.0 else (0.8 * fps_smooth + 0.2 * inst_fps)

                active_dir = (
                    self.get_active_direction() if self.get_active_direction else None
                )
                tracked_dicts = [v.to_dict() for v in tracked]
                lane_polys = self.lane_manager.get_pixel_polygons(w, h)
                annotated = self.detector.annotate_frame(
                    frame,
                    tracked_dicts,
                    lane_polygons=lane_polys,
                    active_direction=active_dir,
                    fps=fps_smooth,
                    data_source="yolov8",
                    total_count=summary["total_detected"],
                )

                jpeg = encode_jpeg(annotated, quality=80)
                with self._lock:
                    self._latest_jpeg = jpeg
                    self._last_detections = tracked_dicts
                    self._processed_frames += 1
                    self._fps = fps_smooth
                    processed = self._processed_frames

                if self.on_frame_update:
                    self.on_frame_update(
                        {
                            "data_source": "yolov8",
                            "mode": "webcam" if is_webcam else "video",
                            "active_direction_counts": summary["active_direction_counts"],
                            "category_counts": summary["category_counts"],
                            "direction_counts": summary["direction_counts"],
                            "active_category_counts": summary["active_category_counts"],
                            "total_detected": summary["total_detected"],
                            "currently_tracked": summary["currently_tracked"],
                            "waiting_counts": summary["active_direction_counts"],
                            "detections": tracked_dicts,
                            "fps": fps_smooth,
                            "processed_frames": processed,
                            "active_direction": active_dir,
                        }
                    )

                sleep_for = min_frame_dt - (time.perf_counter() - loop_start)
                if sleep_for > 0:
                    self._stop_event.wait(sleep_for)
        except Exception as exc:
            logger.exception("Capture loop failed")
            with self._lock:
                self._last_error = str(exc)
                self._latest_jpeg = encode_jpeg(
                    _create_status_frame(
                        "PROCESSING ERROR",
                        str(exc),
                        accent_bgr=(68, 68, 239),
                    )
                )
        finally:
            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    pass
            with self._lock:
                self._running = False
                if self._mode in ("video", "webcam"):
                    self._mode = "idle"
