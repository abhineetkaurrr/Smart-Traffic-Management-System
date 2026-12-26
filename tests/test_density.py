"""Tests for lane ROI assignment and traffic density estimation."""

from __future__ import annotations

import pytest

from traffic.density_estimator import DensityEstimator, DensityLevel
from traffic.lane_manager import LANE_PRESETS, LaneManager


def test_lane_assignment_four_way_intersection():
    lm = LaneManager(preset="four_way_intersection")
    assert lm.assign_direction(500, 100, 1000, 1000) == "NORTH"
    assert lm.assign_direction(500, 900, 1000, 1000) == "SOUTH"
    assert lm.assign_direction(900, 500, 1000, 1000) == "EAST"
    assert lm.assign_direction(100, 500, 1000, 1000) == "WEST"


def test_lane_manager_preset_switching_and_custom_polygons():
    lm = LaneManager()
    lm.set_preset("split_quadrants")
    assert lm.preset == "split_quadrants"
    assert lm.assign_direction(100, 100, 1000, 1000) == "NORTH"
    assert lm.assign_direction(900, 100, 1000, 1000) == "EAST"
    assert lm.assign_direction(900, 900, 1000, 1000) == "SOUTH"
    assert lm.assign_direction(100, 900, 1000, 1000) == "WEST"

    with pytest.raises(ValueError):
        lm.set_preset("nonexistent_preset")

    lm.set_custom_polygons(LANE_PRESETS["top_down"])
    assert lm.preset == "custom"


def test_density_classification_levels():
    est = DensityEstimator(
        lane_capacity=20,
        low_threshold=25.0,
        medium_threshold=50.0,
        high_threshold=75.0,
    )
    assert est.estimate_lane("NORTH", 2).level == DensityLevel.LOW       # 10%
    assert est.estimate_lane("NORTH", 6).level == DensityLevel.MEDIUM    # 30%
    assert est.estimate_lane("NORTH", 12).level == DensityLevel.HIGH     # 60%
    assert est.estimate_lane("NORTH", 18).level == DensityLevel.CRITICAL # 90%
    assert est.estimate_lane("NORTH", 40).density_percent == 100.0       # clamped


def test_density_estimate_all_and_threshold_validation():
    est = DensityEstimator(lane_capacity=10)
    result = est.estimate_all({"NORTH": 2, "EAST": 5, "SOUTH": 8, "WEST": 1})
    assert result["total_vehicles"] == 16
    assert result["overall_density_percent"] == 40.0
    assert result["overall_level"] == "MEDIUM"

    with pytest.raises(ValueError):
        est.update_config(low_threshold=60.0, medium_threshold=50.0, high_threshold=75.0)
