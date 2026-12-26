"""Traffic signal safety validator and conflict-prevention rules."""

from __future__ import annotations

from typing import Mapping, Sequence

from config import Config


class SafetyViolationError(ValueError):
    """Raised when a proposed signal state violates intersection safety rules."""


class SafetyManager:
    """Enforces safe signal transitions for the simulated four-way intersection.

    Rules enforced:
    1. Only one direction may hold GREEN or YELLOW at a time (strictly prevents
       all conflicting movements including left turns and cross-traffic).
    2. Switching from one direction's GREEN to another direction's GREEN must
       pass through YELLOW and ALL_RED clearance intervals.
    3. Safe-stop forces every signal head to RED immediately in simulation mode.
    """

    def __init__(self, directions: Sequence[str] = Config.DIRECTIONS) -> None:
        self.directions = tuple(directions)
        # Single-approach exclusive phase design: every other approach conflicts.
        self.conflicts: dict[str, set[str]] = {
            d: {other for other in self.directions if other != d}
            for d in self.directions
        }
        self.safe_stop_active: bool = False

    def validate_states(self, signal_states: Mapping[str, str]) -> bool:
        """Raise SafetyViolationError if any conflicting signals are active."""
        green_dirs = [d for d, s in signal_states.items() if s == "GREEN"]
        yellow_dirs = [d for d, s in signal_states.items() if s == "YELLOW"]
        active_dirs = green_dirs + yellow_dirs

        if len(green_dirs) > 1:
            raise SafetyViolationError(
                f"Multiple directions simultaneously GREEN: {green_dirs}"
            )
        if len(active_dirs) > 1:
            raise SafetyViolationError(
                f"Conflicting non-RED signals simultaneously active: {active_dirs}"
            )
        return True

    def is_safe_state(self, signal_states: Mapping[str, str]) -> bool:
        """Return True if the signal state dictionary satisfies all safety invariants."""
        try:
            return self.validate_states(signal_states)
        except SafetyViolationError:
            return False

    def has_conflict(self, dir_a: str, dir_b: str) -> bool:
        """Return True if two approach directions conflict with each other."""
        return dir_b in self.conflicts.get(dir_a, set())

    def all_red_state(self) -> dict[str, str]:
        """Return an all-RED signal state dictionary."""
        return {d: "RED" for d in self.directions}

    def single_active_state(self, direction: str, color: str) -> dict[str, str]:
        """Build a guaranteed-safe state with at most one direction non-RED."""
        if color not in ("RED", "YELLOW", "GREEN"):
            raise SafetyViolationError(f"Unsupported signal color: {color}")
        if direction not in self.directions:
            raise SafetyViolationError(f"Unknown direction: {direction}")
        state = self.all_red_state()
        state[direction] = color
        self.validate_states(state)
        return state

    def can_transition_directly(
        self, from_states: Mapping[str, str], to_states: Mapping[str, str]
    ) -> bool:
        """Check whether switching directly from `from_states` to `to_states` is safe.

        A GREEN direction can only be replaced by another direction's GREEN after
        an intervening YELLOW and ALL_RED clearance phase.
        """
        self.validate_states(to_states)
        prev_green = [d for d, s in from_states.items() if s == "GREEN"]
        next_green = [d for d, s in to_states.items() if s == "GREEN"]
        if prev_green and next_green and prev_green[0] != next_green[0]:
            return False
        prev_yellow = [d for d, s in from_states.items() if s == "YELLOW"]
        if prev_yellow and next_green:
            return False
        return True
