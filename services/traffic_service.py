"""Core orchestration service connecting detection, density, signals, DB, and SocketIO."""

from __future__ import annotations

import json
import logging
import threading
import time
from pathlib import Path
from typing import Any, Mapping, Optional

from config import Config
from database.db_manager import DatabaseManager
from detection.vehicle_detector import VehicleDetector
from detection.vehicle_tracker import VehicleTracker
from detection.video_processor import VideoProcessor
from traffic.density_estimator import DensityEstimator
from traffic.lane_manager import LaneManager
from traffic.safety_manager import SafetyManager
from traffic.signal_controller import SignalController
from traffic.simulator import IntersectionSimulator
from traffic.waiting_time_manager import WaitingTimeManager

logger = logging.getLogger(__name__)


class TrafficService:
    """Single cohesive runtime service managing all live traffic subsystems."""

    def __init__(
        self,
        db_manager: DatabaseManager,
        detector: Optional[VehicleDetector] = None,
        socketio: Any = None,
        start_background_loop: bool = True,
        emit_interval: float = Config.SOCKET_EMIT_INTERVAL,
        snapshot_interval: float = Config.DB_SNAPSHOT_INTERVAL,
    ) -> None:
        self.db = db_manager
        self.socketio = socketio
        self.emit_interval = float(emit_interval)
        self.snapshot_interval = float(snapshot_interval)

        saved = self.db.get_settings()
        custom_polys = None
        if saved.get("lane_polygons_json"):
            try:
                custom_polys = json.loads(saved["lane_polygons_json"])
            except Exception:
                custom_polys = None

        self.lane_manager = LaneManager(
            preset=saved.get("lane_preset", Config.DEFAULT_LANE_PRESET),
            custom_polygons=custom_polys,
        )
        self.density_estimator = DensityEstimator(
            lane_capacity=saved.get("lane_capacity", Config.DEFAULT_LANE_CAPACITY),
            low_threshold=saved.get("density_low_threshold", Config.DENSITY_LOW_THRESHOLD),
            medium_threshold=saved.get(
                "density_medium_threshold", Config.DENSITY_MEDIUM_THRESHOLD
            ),
            high_threshold=saved.get("density_high_threshold", Config.DENSITY_HIGH_THRESHOLD),
        )
        self.waiting_manager = WaitingTimeManager(
            max_wait_seconds=saved.get("max_wait_seconds", Config.MAX_WAIT_SECONDS)
        )
        self.safety_manager = SafetyManager()
        self.signal_controller = SignalController(
            waiting_manager=self.waiting_manager,
            safety_manager=self.safety_manager,
            min_green_seconds=saved.get("min_green_seconds", Config.MIN_GREEN_SECONDS),
            max_green_seconds=saved.get("max_green_seconds", Config.MAX_GREEN_SECONDS),
            yellow_seconds=saved.get("yellow_seconds", Config.YELLOW_SECONDS),
            all_red_seconds=saved.get("all_red_seconds", Config.ALL_RED_SECONDS),
            max_wait_seconds=saved.get("max_wait_seconds", Config.MAX_WAIT_SECONDS),
            weight_density=saved.get("weight_density", Config.WEIGHT_DENSITY),
            weight_waiting_count=saved.get(
                "weight_waiting_count", Config.WEIGHT_WAITING_COUNT
            ),
            weight_waiting_time=saved.get(
                "weight_waiting_time", Config.WEIGHT_WAITING_TIME
            ),
            lane_capacity=saved.get("lane_capacity", Config.DEFAULT_LANE_CAPACITY),
            on_transition=self._on_signal_transition,
        )

        self.detector = detector or VehicleDetector(
            confidence_threshold=saved.get(
                "confidence_threshold", Config.DEFAULT_CONFIDENCE_THRESHOLD
            ),
            iou_threshold=saved.get("iou_threshold", Config.DEFAULT_IOU_THRESHOLD),
            device_preference=saved.get("device_preference", Config.DEVICE_PREFERENCE),
            auto_download=saved.get("auto_download_model", Config.AUTO_DOWNLOAD_MODEL),
        )
        self.tracker = VehicleTracker()
        self.simulator = IntersectionSimulator()
        self.video_processor = VideoProcessor(
            detector=self.detector,
            tracker=self.tracker,
            lane_manager=self.lane_manager,
            simulator=self.simulator,
            on_frame_update=self._on_frame_update,
            get_signal_states=self.signal_controller.get_signal_states,
            get_active_direction=self.signal_controller.get_active_direction,
        )

        self._lock = threading.RLock()
        self._last_snapshot_time = time.monotonic()
        self._latest_counts: dict[str, int] = {d: 0 for d in Config.DIRECTIONS}
        self._latest_waiting_counts: dict[str, int] = {d: 0 for d in Config.DIRECTIONS}
        self._latest_category_counts: dict[str, int] = {
            name: 0 for name in Config.VEHICLE_CLASSES.values()
        }
        self._latest_active_category_counts: dict[str, int] = {
            name: 0 for name in Config.VEHICLE_CLASSES.values()
        }
        self._latest_total_detected: int = 0
        self._latest_currently_tracked: int = 0
        self._latest_fps: float = 0.0
        self._latest_processed_frames: int = 0
        self._latest_data_source: str = "simulation"
        self._latest_mode: str = "idle"
        self._latest_density: dict[str, Any] = self.density_estimator.estimate_all(
            self._latest_counts
        )

        self._stop_event = threading.Event()
        self._loop_thread: Optional[threading.Thread] = None
        if start_background_loop:
            self.start_loop()

    def start_loop(self) -> None:
        if self._loop_thread and self._loop_thread.is_alive():
            return
        self._stop_event.clear()
        self._loop_thread = threading.Thread(
            target=self._control_loop, name="TrafficControlLoop", daemon=True
        )
        self._loop_thread.start()

    def shutdown(self) -> None:
        self._stop_event.set()
        self.video_processor.stop()
        if self._loop_thread and self._loop_thread.is_alive():
            self._loop_thread.join(timeout=2.0)

    def _on_signal_transition(self, entry: dict[str, Any]) -> None:
        try:
            self.db.log_signal_transition(entry)
        except Exception:
            logger.exception("Failed to log signal transition to database")

    def _on_frame_update(self, frame_data: dict[str, Any]) -> None:
        with self._lock:
            active_dir = frame_data.get("active_direction_counts", {})
            waiting_counts = frame_data.get("waiting_counts", active_dir)
            self._latest_counts = {
                d: int(active_dir.get(d, 0)) for d in Config.DIRECTIONS
            }
            self._latest_waiting_counts = {
                d: int(waiting_counts.get(d, 0)) for d in Config.DIRECTIONS
            }
            cat = frame_data.get("category_counts", {})
            self._latest_category_counts = {
                k: int(cat.get(k, 0)) for k in Config.VEHICLE_CLASSES.values()
            }
            active_cat = frame_data.get("active_category_counts", cat)
            self._latest_active_category_counts = {
                k: int(active_cat.get(k, 0)) for k in Config.VEHICLE_CLASSES.values()
            }
            self._latest_total_detected = int(frame_data.get("total_detected", 0))
            self._latest_currently_tracked = int(frame_data.get("currently_tracked", 0))
            self._latest_fps = float(frame_data.get("fps", 0.0))
            self._latest_processed_frames = int(frame_data.get("processed_frames", 0))
            self._latest_data_source = str(frame_data.get("data_source", "simulation"))
            self._latest_mode = str(frame_data.get("mode", "idle"))
            self._latest_density = self.density_estimator.estimate_all(
                self._latest_counts
            )
            self.signal_controller.update_traffic_data(
                self._latest_density["lanes"], self._latest_waiting_counts
            )

        if frame_data.get("mode") == "image":
            self._persist_snapshot()
            self._emit_update()

    def _control_loop(self) -> None:
        last_tick = time.monotonic()
        while not self._stop_event.is_set():
            now = time.monotonic()
            dt = max(0.05, min(1.0, now - last_tick))
            last_tick = now

            try:
                with self._lock:
                    density_lanes = self._latest_density["lanes"]
                    waiting_counts = dict(self._latest_waiting_counts)
                self.signal_controller.step(
                    dt=dt,
                    density_lanes=density_lanes,
                    waiting_counts=waiting_counts,
                )

                # Periodically persist telemetry to SQLite while actively running
                if (
                    self.video_processor.is_running
                    and (now - self._last_snapshot_time) >= self.snapshot_interval
                ):
                    self._last_snapshot_time = now
                    self._persist_snapshot()

                self._emit_update()
            except Exception:
                logger.exception("Error in background traffic control loop")

            self._stop_event.wait(self.emit_interval)

    def _persist_snapshot(self) -> None:
        with self._lock:
            data_source = self._latest_data_source
            mode = self._latest_mode
            cat_counts = dict(self._latest_category_counts)
            dir_counts = dict(self._latest_counts)
            total = self._latest_total_detected
            fps = self._latest_fps
            lanes = dict(self._latest_density["lanes"])
        waits = self.waiting_manager.get_current_waits()
        avg_waits = self.waiting_manager.get_average_waits()

        self.db.log_detection_snapshot(
            data_source=data_source,
            mode=mode,
            category_counts=cat_counts,
            direction_counts=dir_counts,
            total_vehicles=total,
            fps=fps,
        )
        self.db.log_density_snapshot(
            data_source=data_source,
            lanes=lanes,
            current_waits=waits,
            avg_waits=avg_waits,
        )

    def _emit_update(self) -> None:
        if self.socketio is None:
            return
        try:
            self.socketio.emit("traffic_update", self.get_overview_state())
        except Exception:
            pass

    def start_demo(self) -> dict[str, Any]:
        self.video_processor.start_demo()
        with self._lock:
            self._latest_data_source = "simulation"
            self._latest_mode = "demo"
        self._emit_update()
        return self.get_overview_state()

    def start_webcam(self, camera_index: int = Config.DEFAULT_CAMERA_INDEX) -> dict[str, Any]:
        self.video_processor.start_webcam(camera_index)
        with self._lock:
            self._latest_data_source = "yolov8"
            self._latest_mode = "webcam"
        self._emit_update()
        return self.get_overview_state()

    def start_video(self, video_path: Path | str, loop: bool = True) -> dict[str, Any]:
        self.video_processor.start_video(video_path, loop=loop)
        with self._lock:
            self._latest_data_source = "yolov8"
            self._latest_mode = "video"
        self._emit_update()
        return self.get_overview_state()

    def stop_stream(self) -> dict[str, Any]:
        self.video_processor.stop()
        with self._lock:
            self._latest_mode = "idle"
            self._latest_fps = 0.0
        self._emit_update()
        return self.get_overview_state()

    def process_image(self, image_path: Path | str, output_path: Path | str) -> dict[str, Any]:
        result = self.video_processor.process_image(image_path, output_path)
        return result

    def apply_settings(self, updates: Mapping[str, Any]) -> dict[str, Any]:
        saved = self.db.update_settings(updates)
        self.detector.update_thresholds(
            confidence_threshold=saved.get("confidence_threshold"),
            iou_threshold=saved.get("iou_threshold"),
        )
        if "device_preference" in updates:
            self.detector.device_preference = str(saved.get("device_preference", "auto"))
        if "auto_download_model" in updates:
            self.detector.auto_download = bool(saved.get("auto_download_model", True))

        self.density_estimator.update_config(
            lane_capacity=saved.get("lane_capacity"),
            low_threshold=saved.get("density_low_threshold"),
            medium_threshold=saved.get("density_medium_threshold"),
            high_threshold=saved.get("density_high_threshold"),
        )
        self.signal_controller.update_config(
            min_green_seconds=saved.get("min_green_seconds"),
            max_green_seconds=saved.get("max_green_seconds"),
            yellow_seconds=saved.get("yellow_seconds"),
            all_red_seconds=saved.get("all_red_seconds"),
            max_wait_seconds=saved.get("max_wait_seconds"),
            weight_density=saved.get("weight_density"),
            weight_waiting_count=saved.get("weight_waiting_count"),
            weight_waiting_time=saved.get("weight_waiting_time"),
            lane_capacity=saved.get("lane_capacity"),
        )
        if saved.get("lane_polygons_json"):
            try:
                self.lane_manager.set_custom_polygons(
                    json.loads(saved["lane_polygons_json"])
                )
            except Exception as exc:
                logger.warning("Ignoring invalid custom lane polygons: %s", exc)
        elif saved.get("lane_preset") and saved["lane_preset"] != "custom":
            try:
                self.lane_manager.set_preset(saved["lane_preset"])
            except Exception as exc:
                logger.warning("Ignoring unknown lane preset: %s", exc)

        with self._lock:
            self._latest_density = self.density_estimator.estimate_all(
                self._latest_counts
            )
        self._emit_update()
        return saved

    def reset_settings(self) -> dict[str, Any]:
        defaults = self.db.reset_settings()
        return self.apply_settings(defaults)

    def get_overview_state(self) -> dict[str, Any]:
        stream_status = self.video_processor.get_status()
        signal_status = self.signal_controller.get_status()
        with self._lock:
            density = dict(self._latest_density)
            counts = dict(self._latest_counts)
            cat_counts = dict(self._latest_category_counts)
            active_cat = dict(self._latest_active_category_counts)
            total_det = self._latest_total_detected
            tracked = self._latest_currently_tracked
            fps = self._latest_fps
            processed_frames = self._latest_processed_frames
            data_source = self._latest_data_source
            mode = self._latest_mode

        system_status = "SAFE_STOP" if signal_status["safe_stop_active"] else (
            "ACTIVE" if stream_status["running"] else "STANDBY"
        )
        return {
            "system_status": system_status,
            "data_source": data_source,
            "mode": mode,
            "total_vehicles": total_det,
            "currently_tracked": tracked,
            "category_counts": cat_counts,
            "active_category_counts": active_cat,
            "lane_counts": counts,
            "density": density,
            "signals": signal_status,
            "fps": round(fps, 1),
            "processed_frames": processed_frames,
            "stream": stream_status,
            "detector": self.detector.get_status(),
            "lanes": self.lane_manager.get_config(),
            "detections": self.video_processor.get_latest_detections()[:40],
        }
