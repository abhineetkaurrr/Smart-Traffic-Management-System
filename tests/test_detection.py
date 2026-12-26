"""Tests for YOLOv8 detection integration, tracking IDs, and duplicate-free counting."""

from __future__ import annotations

import numpy as np

from detection.vehicle_tracker import VehicleTracker, compute_iou


def test_yolov8_filters_vehicle_classes_and_confidence(mock_detector):
    dummy_frame = np.zeros((540, 960, 3), dtype=np.uint8)
    detections = mock_detector.detect(dummy_frame)

    # Person (cls 0) and low-conf car (0.12) must be excluded
    assert len(detections) == 4
    classes = {d.class_name for d in detections}
    assert classes == {"car", "motorcycle", "bus", "truck"}
    assert all(d.confidence >= 0.35 for d in detections)


def test_yolov8_track_returns_persistent_ids(mock_detector):
    dummy_frame = np.zeros((540, 960, 3), dtype=np.uint8)
    detections = mock_detector.track(dummy_frame, persist=True)
    ids = [d.track_id for d in detections]
    assert ids == [101, 102, 103, 104]


def test_iou_calculation():
    assert compute_iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert compute_iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0
    overlap = compute_iou((0, 0, 10, 10), (5, 0, 15, 10))
    assert abs(overlap - (50.0 / 150.0)) < 1e-6


def test_tracker_prevents_duplicate_counting_with_iou_matching():
    tracker = VehicleTracker(max_disappeared=5, iou_threshold=0.2)

    frame1 = [
        {"class_id": 2, "class_name": "car", "confidence": 0.9, "bbox": (100, 100, 160, 160)},
        {"class_id": 7, "class_name": "truck", "confidence": 0.8, "bbox": (400, 200, 480, 280)},
    ]
    t1 = tracker.update(frame1, ["NORTH", "EAST"])
    ids_f1 = {v.track_id for v in t1}
    assert len(ids_f1) == 2

    # Slightly shifted detections across frames must retain same IDs and NOT double-count
    frame2 = [
        {"class_id": 2, "class_name": "car", "confidence": 0.92, "bbox": (106, 104, 166, 164)},
        {"class_id": 7, "class_name": "truck", "confidence": 0.83, "bbox": (405, 202, 485, 282)},
    ]
    t2 = tracker.update(frame2, ["NORTH", "EAST"])
    ids_f2 = {v.track_id for v in t2}
    assert ids_f2 == ids_f1

    summary = tracker.get_summary()
    assert summary["total_detected"] == 2
    assert summary["currently_tracked"] == 2
    assert summary["category_counts"]["car"] == 1
    assert summary["category_counts"]["truck"] == 1
    assert summary["direction_counts"]["NORTH"] == 1
    assert summary["direction_counts"]["EAST"] == 1


def test_tracker_handles_external_bytetrack_ids():
    tracker = VehicleTracker()
    dets = [
        {"track_id": 7, "class_id": 5, "class_name": "bus", "confidence": 0.88, "bbox": (10, 10, 80, 60)},
    ]
    tracker.update(dets, ["WEST"])
    tracker.update(dets, ["WEST"])  # Same ID seen again

    summary = tracker.get_summary()
    assert summary["total_detected"] == 1
    assert summary["category_counts"]["bus"] == 1
    assert summary["direction_counts"]["WEST"] == 1
