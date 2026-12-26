"""Tests for adaptive signal scheduling, clearance phases, safety, and fairness."""

from __future__ import annotations

import pytest

from traffic.safety_manager import SafetyManager, SafetyViolationError
from traffic.signal_controller import SignalController, SignalPhase


def test_safety_manager_blocks_conflicting_greens():
    sm = SafetyManager()
    assert sm.is_safe_state({"NORTH": "GREEN", "EAST": "RED", "SOUTH": "RED", "WEST": "RED"})
    assert not sm.is_safe_state({"NORTH": "GREEN", "EAST": "GREEN", "SOUTH": "RED", "WEST": "RED"})
    with pytest.raises(SafetyViolationError):
        sm.validate_states({"NORTH": "GREEN", "SOUTH": "YELLOW", "EAST": "RED", "WEST": "RED"})

    # Direct green-to-green without yellow/all-red is prohibited
    assert not sm.can_transition_directly(
        {"NORTH": "GREEN", "EAST": "RED", "SOUTH": "RED", "WEST": "RED"},
        {"NORTH": "RED", "EAST": "GREEN", "SOUTH": "RED", "WEST": "RED"},
    )


def test_green_duration_respects_min_and_max_bounds():
    sc = SignalController(
        min_green_seconds=10, max_green_seconds=40, max_wait_seconds=30, lane_capacity=15
    )
    empty_density = {d: {"vehicle_count": 0, "density_percent": 0.0} for d in sc.directions}
    full_density = {d: {"vehicle_count": 30, "density_percent": 100.0} for d in sc.directions}

    low_dur = sc.calculate_green_duration("NORTH", empty_density, {d: 0 for d in sc.directions})
    assert low_dur == 10

    # At full congestion with zero wait, duration scales strongly within bounds
    high_no_wait = sc.calculate_green_duration("EAST", full_density, {d: 30 for d in sc.directions})
    assert 30 <= high_no_wait <= 40

    # At full congestion + max wait, duration reaches exact max_green_seconds
    sc.waiting_manager.update(dt=30.0, active_green_direction="NORTH", waiting_counts={d: 30 for d in sc.directions})
    high_with_wait = sc.calculate_green_duration("EAST", full_density, {d: 30 for d in sc.directions})
    assert high_with_wait == 40


def test_mandatory_yellow_and_all_red_transitions_never_conflict():
    sc = SignalController(min_green_seconds=10, max_green_seconds=30, yellow_seconds=3, all_red_seconds=2)
    observed_phases: list[str] = []

    for _ in range(40):
        status = sc.step(dt=1.0)
        states = status["signal_states"]
        # Safety invariant must hold on every single tick
        assert sum(1 for v in states.values() if v == "GREEN") <= 1
        assert sum(1 for v in states.values() if v in ("GREEN", "YELLOW")) <= 1
        if not observed_phases or observed_phases[-1] != status["phase"]:
            observed_phases.append(status["phase"])

    # Verify GREEN -> YELLOW -> ALL_RED -> GREEN transition pattern occurred
    assert "YELLOW" in observed_phases
    assert "ALL_RED" in observed_phases
    for idx in range(len(observed_phases) - 2):
        if observed_phases[idx] == "GREEN":
            assert observed_phases[idx + 1] == "YELLOW"
            assert observed_phases[idx + 2] == "ALL_RED"


def test_fairness_prevents_starvation_of_low_density_lane():
    sc = SignalController(
        min_green_seconds=10,
        max_green_seconds=30,
        yellow_seconds=3,
        all_red_seconds=2,
        max_wait_seconds=30,
    )
    density = {
        "NORTH": {"vehicle_count": 15, "density_percent": 100.0},
        "EAST": {"vehicle_count": 14, "density_percent": 93.0},
        "SOUTH": {"vehicle_count": 1, "density_percent": 6.7},
        "WEST": {"vehicle_count": 12, "density_percent": 80.0},
    }
    waiting = {"NORTH": 15, "EAST": 14, "SOUTH": 1, "WEST": 12}

    # Push SOUTH past max_wait_seconds while EAST and WEST were served recently
    sc.waiting_manager.update(dt=35.0, active_green_direction="NORTH", waiting_counts=waiting)
    sc.waiting_manager.mark_served("EAST")
    sc.waiting_manager.mark_served("WEST")
    sc.waiting_manager.update(dt=5.0, active_green_direction="NORTH", waiting_counts=waiting)
    chosen, reason = sc.select_next_direction(exclude_current=True, density_map=density, waiting_counts=waiting)
    assert chosen == "SOUTH"
    assert "Anti-starvation" in reason


def test_manual_override_uses_safe_clearance_and_safe_stop_works():
    sc = SignalController(min_green_seconds=8, max_green_seconds=30, yellow_seconds=3, all_red_seconds=2)
    assert sc.get_signal_states()["NORTH"] == "GREEN"

    # Manual override to EAST must NOT jump straight to EAST GREEN
    st = sc.manual_override("EAST", duration_seconds=15)
    assert st["phase"] == SignalPhase.YELLOW.value
    assert st["signal_states"]["NORTH"] == "YELLOW"
    assert st["signal_states"]["EAST"] == "RED"

    # Step through yellow (3s) -> ALL_RED
    st = sc.step(dt=3.0)
    assert st["phase"] == SignalPhase.ALL_RED.value
    assert all(c == "RED" for c in st["signal_states"].values())

    # Step through all-red (2s) -> EAST GREEN
    st = sc.step(dt=2.0)
    assert st["phase"] == SignalPhase.GREEN.value
    assert st["signal_states"]["EAST"] == "GREEN"
    assert st["current_duration"] == 15.0

    # Safe stop immediately sets all signals RED
    stopped = sc.trigger_safe_stop("test stop")
    assert stopped["phase"] == SignalPhase.SAFE_STOP.value
    assert all(c == "RED" for c in stopped["signal_states"].values())

    # Resuming transitions safely via ALL_RED
    resumed = sc.resume_adaptive()
    assert resumed["phase"] == SignalPhase.ALL_RED.value
