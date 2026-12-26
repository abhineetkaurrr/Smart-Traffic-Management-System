"""Shared pytest fixtures using in-memory SQLite and mocked YOLOv8 outputs."""

from __future__ import annotations

from types import SimpleNamespace
import numpy as np
import pytest

from app import create_app
from config import TestConfig
from detection.vehicle_detector import VehicleDetector


class FakeBoxes:
    """Mimics Ultralytics Results.boxes with numpy-backed tensors."""

    def __init__(self, xyxy, conf, cls, ids=None):
        self.xyxy = np.asarray(xyxy, dtype=np.float32)
        self.conf = np.asarray(conf, dtype=np.float32)
        self.cls = np.asarray(cls, dtype=np.float32)
        self.id = np.asarray(ids, dtype=np.float32) if ids is not None else None

    def __len__(self):
        return len(self.xyxy)


class FakeYOLOModel:
    """Deterministic fake YOLOv8 model for fast unit/integration tests."""

    def __init__(self, detections=None):
        self._detections = detections or [
            # (x1, y1, x2, y2, conf, cls_id, track_id)
            (400, 80, 460, 140, 0.91, 2, 101),  # car (NORTH)
            (720, 250, 810, 310, 0.85, 7, 102), # truck (EAST)
            (420, 420, 470, 490, 0.78, 3, 103), # motorcycle (SOUTH)
            (100, 240, 180, 310, 0.82, 5, 104), # bus (WEST)
            (50, 50, 90, 120, 0.95, 0, 999),    # person -> MUST be filtered out
            (200, 200, 240, 240, 0.12, 2, 998), # low-conf car -> filtered out
        ]

    def _build_results(self):
        xyxy = [d[:4] for d in self._detections]
        conf = [d[4] for d in self._detections]
        cls = [d[5] for d in self._detections]
        ids = [d[6] for d in self._detections]
        return [SimpleNamespace(boxes=FakeBoxes(xyxy, conf, cls, ids))]

    def predict(self, **_kwargs):
        return self._build_results()

    def track(self, **_kwargs):
        return self._build_results()


@pytest.fixture()
def mock_detector():
    return VehicleDetector(
        confidence_threshold=0.35,
        iou_threshold=0.45,
        device_preference="cpu",
        auto_download=False,
        model_instance=FakeYOLOModel(),
    )


@pytest.fixture()
def app(mock_detector, tmp_path):
    flask_app, _socketio = create_app(
        TestConfig,
        detector=mock_detector,
        start_background_loop=False,
    )
    flask_app.config["UPLOAD_FOLDER"] = tmp_path / "uploads"
    flask_app.config["PROCESSED_FOLDER"] = tmp_path / "processed"
    flask_app.config["EXPORTS_FOLDER"] = tmp_path / "exports"
    yield flask_app
    flask_app.config["TRAFFIC_SERVICE"].shutdown()
    flask_app.config["DB_MANAGER"].dispose()


@pytest.fixture()
def client(app):
    return app.test_client()
