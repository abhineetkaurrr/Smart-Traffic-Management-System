"""Tests for per-direction waiting-time tracking and starvation detection."""

from __future__ import annotations

from traffic.waiting_time_manager import WaitingTimeManager


def test_waiting_time_accumulates_and_resets_on_green():
    wm = WaitingTimeManager(max_wait_seconds=30.0)
    wm.update(dt=10.0, active_green_direction="NORTH", waiting_counts={"NORTH": 2, "EAST": 5, "SOUTH": 1, "WEST": 0})
    waits = wm.get_current_waits()

    assert waits["NORTH"] == 0.0
    assert waits["EAST"] == 10.0
    assert waits["SOUTH"] == 10.0
    assert waits["WEST"] == 2.5  # slow aging when empty

    served_wait = wm.mark_served("EAST")
    assert served_wait == 10.0
    assert wm.get_current_waits()["EAST"] == 0.0
    assert wm.get_average_waits()["EAST"] == 10.0


def test_overdue_directions_detected_for_anti_starvation():
    wm = WaitingTimeManager(max_wait_seconds=20.0)
    wm.update(dt=25.0, active_green_direction="NORTH", waiting_counts={"NORTH": 10, "SOUTH": 1, "EAST": 4, "WEST": 0})
    overdue = wm.get_overdue_directions()
    assert "SOUTH" in overdue
    assert "EAST" in overdue
    assert "NORTH" not in overdue
