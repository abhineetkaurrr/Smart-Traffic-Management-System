"""Fair, waiting-time-aware adaptive traffic signal controller (simulation only)."""

from __future__ import annotations

import logging
import threading
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Callable, Mapping, Optional, Sequence

from config import Config
from traffic.safety_manager import SafetyManager
from traffic.waiting_time_manager import WaitingTimeManager

logger = logging.getLogger(__name__)


class SignalPhase(str, Enum):
    """Finite-state machine phases for the intersection controller."""

    GREEN = "GREEN"
    YELLOW = "YELLOW"
    ALL_RED = "ALL_RED"
    SAFE_STOP = "SAFE_STOP"


class SignalController:
    """Thread-safe adaptive four-way traffic signal scheduler.

    Scheduling priority formula for each candidate direction `d`:
        score(d) = w_density * (density_pct / 100)
                 + w_count   * min(waiting_count / lane_capacity, 1.0)
                 + w_wait    * min(waiting_time / max_wait_seconds, 1.5)

    Fairness guarantee:
        If any direction has waited >= max_wait_seconds, it is treated as overdue
        and promoted ahead of non-overdue directions so no lane is starved.

    Safety guarantee:
        Every green switch strictly follows GREEN -> YELLOW -> ALL_RED -> GREEN.
        No conflicting directions can ever be green simultaneously.
    """

    def __init__(
        self,
        waiting_manager: Optional[WaitingTimeManager] = None,
        safety_manager: Optional[SafetyManager] = None,
        min_green_seconds: int = Config.MIN_GREEN_SECONDS,
        max_green_seconds: int = Config.MAX_GREEN_SECONDS,
        yellow_seconds: int = Config.YELLOW_SECONDS,
        all_red_seconds: int = Config.ALL_RED_SECONDS,
        max_wait_seconds: int = Config.MAX_WAIT_SECONDS,
        weight_density: float = Config.WEIGHT_DENSITY,
        weight_waiting_count: float = Config.WEIGHT_WAITING_COUNT,
        weight_waiting_time: float = Config.WEIGHT_WAITING_TIME,
        lane_capacity: int = Config.DEFAULT_LANE_CAPACITY,
        directions: Sequence[str] = Config.DIRECTIONS,
        on_transition: Optional[Callable[[dict[str, Any]], None]] = None,
    ) -> None:
        self.directions = tuple(directions)
        self.waiting_manager = waiting_manager or WaitingTimeManager(
            max_wait_seconds=max_wait_seconds, directions=self.directions
        )
        self.safety_manager = safety_manager or SafetyManager(directions=self.directions)
        self.on_transition = on_transition

        self._lock = threading.RLock()
        self.min_green_seconds = max(3, int(min_green_seconds))
        self.max_green_seconds = max(self.min_green_seconds, int(max_green_seconds))
        self.yellow_seconds = max(1, int(yellow_seconds))
        self.all_red_seconds = max(1, int(all_red_seconds))
        self.lane_capacity = max(1, int(lane_capacity))
        self.weight_density = float(weight_density)
        self.weight_waiting_count = float(weight_waiting_count)
        self.weight_waiting_time = float(weight_waiting_time)

        # State machine state
        self._active_direction: Optional[str] = self.directions[0]
        self._phase: SignalPhase = SignalPhase.GREEN
        self._current_duration: float = float(self.min_green_seconds)
        self._time_remaining: float = float(self.min_green_seconds)
        self._signal_states: dict[str, str] = self.safety_manager.single_active_state(
            self.directions[0], "GREEN"
        )
        self._mode: str = "ADAPTIVE"  # ADAPTIVE | MANUAL_OVERRIDE | SAFE_STOP
        self._pending_next_direction: Optional[str] = None
        self._manual_target_direction: Optional[str] = None
        self._manual_hold_seconds: Optional[float] = None
        self._last_density: dict[str, dict[str, Any]] = {
            d: {"vehicle_count": 0, "density_percent": 0.0, "level": "LOW"}
            for d in self.directions
        }
        self._total_green_allocated: dict[str, float] = {d: 0.0 for d in self.directions}
        self._total_green_allocated[self.directions[0]] = float(self.min_green_seconds)
        self._green_cycles: dict[str, int] = {d: 0 for d in self.directions}
        self._green_cycles[self.directions[0]] = 1
        self._last_reason: str = "Initial startup phase"
        self._recent_history: list[dict[str, Any]] = []
        self._transition_count: int = 0
        self._phase_scores: dict[str, float] = {d: 0.0 for d in self.directions}
        self._record_transition(
            from_direction=None,
            to_direction=self.directions[0],
            from_phase="INIT",
            to_phase=SignalPhase.GREEN.value,
            duration=self._current_duration,
            reason=self._last_reason,
            wait_time_at_switch=0.0,
        )

    def update_config(
        self,
        min_green_seconds: Optional[int] = None,
        max_green_seconds: Optional[int] = None,
        yellow_seconds: Optional[int] = None,
        all_red_seconds: Optional[int] = None,
        max_wait_seconds: Optional[int] = None,
        weight_density: Optional[float] = None,
        weight_waiting_count: Optional[float] = None,
        weight_waiting_time: Optional[float] = None,
        lane_capacity: Optional[int] = None,
    ) -> None:
        with self._lock:
            if min_green_seconds is not None:
                self.min_green_seconds = max(3, int(min_green_seconds))
            if max_green_seconds is not None:
                self.max_green_seconds = max(
                    self.min_green_seconds, int(max_green_seconds)
                )
            if self.max_green_seconds < self.min_green_seconds:
                self.max_green_seconds = self.min_green_seconds
            if yellow_seconds is not None:
                self.yellow_seconds = max(1, int(yellow_seconds))
            if all_red_seconds is not None:
                self.all_red_seconds = max(1, int(all_red_seconds))
            if max_wait_seconds is not None:
                self.waiting_manager.set_max_wait(float(max_wait_seconds))
            if weight_density is not None:
                self.weight_density = max(0.0, float(weight_density))
            if weight_waiting_count is not None:
                self.weight_waiting_count = max(0.0, float(weight_waiting_count))
            if weight_waiting_time is not None:
                self.weight_waiting_time = max(0.0, float(weight_waiting_time))
            if lane_capacity is not None:
                self.lane_capacity = max(1, int(lane_capacity))

    def compute_priority_scores(
        self,
        density_map: Optional[Mapping[str, dict[str, Any]]] = None,
        waiting_counts: Optional[Mapping[str, int]] = None,
        current_waits: Optional[Mapping[str, float]] = None,
    ) -> dict[str, float]:
        """Compute fair adaptive priority scores for every direction."""
        with self._lock:
            densities = density_map if density_map is not None else self._last_density
            waits = (
                current_waits
                if current_waits is not None
                else self.waiting_manager.get_current_waits()
            )
            w_counts = (
                waiting_counts
                if waiting_counts is not None
                else self.waiting_manager.get_waiting_counts()
            )
            max_wait = max(1.0, self.waiting_manager.max_wait_seconds)

            scores: dict[str, float] = {}
            for d in self.directions:
                d_info = densities.get(d, {})
                density_norm = max(0.0, min(1.0, float(d_info.get("density_percent", 0.0)) / 100.0))
                count = max(0, int(w_counts.get(d, d_info.get("vehicle_count", 0))))
                count_norm = min(1.0, count / self.lane_capacity)
                wait_s = max(0.0, float(waits.get(d, 0.0)))
                wait_norm = min(1.5, wait_s / max_wait)

                score = (
                    self.weight_density * density_norm
                    + self.weight_waiting_count * count_norm
                    + self.weight_waiting_time * wait_norm
                )
                # Explicit anti-starvation boost once a direction reaches max_wait_seconds
                if wait_s >= max_wait:
                    score += 2.0 + (wait_s - max_wait) / max_wait
                scores[d] = round(score, 4)

            self._phase_scores = scores
            return dict(scores)

    def calculate_green_duration(
        self,
        direction: str,
        density_map: Optional[Mapping[str, dict[str, Any]]] = None,
        waiting_counts: Optional[Mapping[str, int]] = None,
    ) -> int:
        """Compute bounded dynamic GREEN duration in [min_green, max_green]."""
        with self._lock:
            densities = density_map if density_map is not None else self._last_density
            w_counts = (
                waiting_counts
                if waiting_counts is not None
                else self.waiting_manager.get_waiting_counts()
            )
            d_info = densities.get(direction, {})
            density_norm = max(0.0, min(1.0, float(d_info.get("density_percent", 0.0)) / 100.0))
            count = max(0, int(w_counts.get(direction, d_info.get("vehicle_count", 0))))
            count_norm = min(1.0, count / self.lane_capacity)
            wait_s = self.waiting_manager.get_current_waits().get(direction, 0.0)
            wait_norm = min(1.0, wait_s / max(1.0, self.waiting_manager.max_wait_seconds))

            demand = 0.55 * density_norm + 0.30 * count_norm + 0.15 * wait_norm
            span = self.max_green_seconds - self.min_green_seconds
            duration = self.min_green_seconds + round(span * demand)
            return max(self.min_green_seconds, min(self.max_green_seconds, int(duration)))

    def select_next_direction(
        self,
        exclude_current: bool = True,
        density_map: Optional[Mapping[str, dict[str, Any]]] = None,
        waiting_counts: Optional[Mapping[str, int]] = None,
    ) -> tuple[str, str]:
        """Select the next traffic direction and explain why it was chosen."""
        with self._lock:
            if self._manual_target_direction in self.directions:
                chosen = self._manual_target_direction
                return chosen, f"Manual override requested for {chosen}"

            scores = self.compute_priority_scores(density_map, waiting_counts)
            overdue = self.waiting_manager.get_overdue_directions()
            if overdue:
                for cand in overdue:
                    if not exclude_current or cand != self._active_direction:
                        waits = self.waiting_manager.get_current_waits()
                        return (
                            cand,
                            f"Anti-starvation priority ({waits.get(cand, 0):.0f}s wait >= "
                            f"{self.waiting_manager.max_wait_seconds:.0f}s limit)",
                        )

            candidates = [
                d
                for d in self.directions
                if (not exclude_current or d != self._active_direction)
            ]
            if not candidates:
                candidates = list(self.directions)

            # Tie-break deterministically by current waiting time, then direction order
            waits = self.waiting_manager.get_current_waits()
            candidates.sort(
                key=lambda d: (scores.get(d, 0.0), waits.get(d, 0.0)),
                reverse=True,
            )
            chosen = candidates[0]
            densities = density_map if density_map is not None else self._last_density
            d_pct = densities.get(chosen, {}).get("density_percent", 0.0)
            w_s = waits.get(chosen, 0.0)
            reason = (
                f"Adaptive score {scores.get(chosen, 0.0):.2f} "
                f"(density {d_pct:.0f}%, wait {w_s:.0f}s)"
            )
            return chosen, reason

    def update_traffic_data(
        self,
        density_lanes: Mapping[str, dict[str, Any]],
        waiting_counts: Optional[Mapping[str, int]] = None,
    ) -> None:
        """Feed latest lane-wise density and queue counts into the controller."""
        with self._lock:
            for d in self.directions:
                if d in density_lanes:
                    self._last_density[d] = dict(density_lanes[d])
            if waiting_counts is not None:
                self.waiting_manager.update(
                    dt=0.0,
                    active_green_direction=self._active_green_dir(),
                    waiting_counts=waiting_counts,
                    paused=(self._phase == SignalPhase.SAFE_STOP),
                )
            self.compute_priority_scores(self._last_density, waiting_counts)

    def _active_green_dir(self) -> Optional[str]:
        if self._phase == SignalPhase.GREEN:
            return self._active_direction
        return None

    def _record_transition(
        self,
        from_direction: Optional[str],
        to_direction: Optional[str],
        from_phase: str,
        to_phase: str,
        duration: float,
        reason: str,
        wait_time_at_switch: float,
    ) -> None:
        self._transition_count += 1
        entry = {
            "id": self._transition_count,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "from_direction": from_direction,
            "to_direction": to_direction,
            "from_phase": from_phase,
            "to_phase": to_phase,
            "duration_seconds": round(float(duration), 1),
            "mode": self._mode,
            "reason": reason,
            "wait_time_at_switch": round(float(wait_time_at_switch), 2),
            "signal_states": dict(self._signal_states),
        }
        self._recent_history.insert(0, entry)
        if len(self._recent_history) > 100:
            self._recent_history = self._recent_history[:100]
        if self.on_transition:
            try:
                self.on_transition(entry)
            except Exception:
                logger.exception("Signal transition callback failed")

    def step(
        self,
        dt: float,
        density_lanes: Optional[Mapping[str, dict[str, Any]]] = None,
        waiting_counts: Optional[Mapping[str, int]] = None,
    ) -> dict[str, Any]:
        """Advance the signal controller state machine by `dt` seconds."""
        elapsed = max(0.0, float(dt))
        with self._lock:
            if density_lanes is not None:
                for d in self.directions:
                    if d in density_lanes:
                        self._last_density[d] = dict(density_lanes[d])

            self.waiting_manager.update(
                dt=elapsed,
                active_green_direction=self._active_green_dir(),
                waiting_counts=waiting_counts,
                paused=(self._phase == SignalPhase.SAFE_STOP),
            )

            if self._phase == SignalPhase.SAFE_STOP:
                return self.get_status()

            self._time_remaining -= elapsed
            # Guard against huge dt jumps by looping state transitions cleanly
            safety_counter = 0
            while self._time_remaining <= 0.0 and safety_counter < 6:
                safety_counter += 1
                overflow = abs(self._time_remaining)
                self._advance_phase()
                self._time_remaining -= overflow

            self.safety_manager.validate_states(self._signal_states)
            self.compute_priority_scores(self._last_density, waiting_counts)
            return self.get_status()

    def _advance_phase(self) -> None:
        """Transition safely to the next signal phase."""
        prev_phase = self._phase
        prev_dir = self._active_direction

        if prev_phase == SignalPhase.GREEN:
            # Always enter mandatory YELLOW clearance
            next_dir, reason = self.select_next_direction(exclude_current=True)
            self._pending_next_direction = next_dir
            self._last_reason = reason
            self._phase = SignalPhase.YELLOW
            self._signal_states = self.safety_manager.single_active_state(
                prev_dir or self.directions[0], "YELLOW"
            )
            self._current_duration = float(self.yellow_seconds)
            self._time_remaining = float(self.yellow_seconds)
            self._record_transition(
                from_direction=prev_dir,
                to_direction=prev_dir,
                from_phase=prev_phase.value,
                to_phase=SignalPhase.YELLOW.value,
                duration=self._current_duration,
                reason=f"Clearing {prev_dir} before switching to {next_dir}",
                wait_time_at_switch=0.0,
            )

        elif prev_phase == SignalPhase.YELLOW:
            # Always enter mandatory ALL_RED clearance before granting new GREEN
            self._phase = SignalPhase.ALL_RED
            self._signal_states = self.safety_manager.all_red_state()
            self._current_duration = float(self.all_red_seconds)
            self._time_remaining = float(self.all_red_seconds)
            self._record_transition(
                from_direction=prev_dir,
                to_direction=None,
                from_phase=prev_phase.value,
                to_phase=SignalPhase.ALL_RED.value,
                duration=self._current_duration,
                reason="Mandatory all-red intersection clearance interval",
                wait_time_at_switch=0.0,
            )

        elif prev_phase == SignalPhase.ALL_RED:
            if self._manual_target_direction in self.directions:
                next_dir = self._manual_target_direction
                reason = f"Manual override activated for {next_dir}"
                duration = (
                    float(self._manual_hold_seconds)
                    if self._manual_hold_seconds is not None
                    else float(self.calculate_green_duration(next_dir))
                )
                self._manual_target_direction = None
                self._manual_hold_seconds = None
            else:
                next_dir = self._pending_next_direction
                if not next_dir or next_dir not in self.directions:
                    next_dir, reason = self.select_next_direction(exclude_current=True)
                else:
                    reason = self._last_reason
                duration = float(self.calculate_green_duration(next_dir))
                self._mode = "ADAPTIVE"

            waited = self.waiting_manager.mark_served(next_dir)
            self._active_direction = next_dir
            self._pending_next_direction = None
            self._phase = SignalPhase.GREEN
            self._signal_states = self.safety_manager.single_active_state(
                next_dir, "GREEN"
            )
            self._current_duration = duration
            self._time_remaining = duration
            self._last_reason = reason
            self._total_green_allocated[next_dir] = (
                self._total_green_allocated.get(next_dir, 0.0) + duration
            )
            self._green_cycles[next_dir] = self._green_cycles.get(next_dir, 0) + 1
            self._record_transition(
                from_direction=prev_dir,
                to_direction=next_dir,
                from_phase=prev_phase.value,
                to_phase=SignalPhase.GREEN.value,
                duration=duration,
                reason=reason,
                wait_time_at_switch=waited,
            )

    def manual_override(
        self, direction: str, duration_seconds: Optional[int] = None
    ) -> dict[str, Any]:
        """Request manual green for a direction while preserving safe clearance.

        If a different direction is currently GREEN, the controller immediately
        enters YELLOW -> ALL_RED before granting GREEN to `direction`.
        """
        target = direction.upper().strip()
        if target not in self.directions:
            raise ValueError(
                f"Invalid direction '{direction}'. Must be one of {self.directions}."
            )
        clamped_duration: Optional[int] = None
        if duration_seconds is not None:
            clamped_duration = max(
                self.min_green_seconds,
                min(self.max_green_seconds, int(duration_seconds)),
            )

        with self._lock:
            self._mode = "MANUAL_OVERRIDE"
            self.safety_manager.safe_stop_active = False
            self._manual_target_direction = target
            self._manual_hold_seconds = clamped_duration

            if self._phase == SignalPhase.SAFE_STOP:
                # Transition via ALL_RED before activating manual green
                self._pending_next_direction = target
                self._phase = SignalPhase.ALL_RED
                self._signal_states = self.safety_manager.all_red_state()
                self._current_duration = float(self.all_red_seconds)
                self._time_remaining = float(self.all_red_seconds)
                self._record_transition(
                    from_direction=None,
                    to_direction=None,
                    from_phase=SignalPhase.SAFE_STOP.value,
                    to_phase=SignalPhase.ALL_RED.value,
                    duration=self._current_duration,
                    reason=f"Clearing from SAFE_STOP before manual override to {target}",
                    wait_time_at_switch=0.0,
                )
            elif self._phase == SignalPhase.GREEN and self._active_direction == target:
                new_dur = float(
                    clamped_duration
                    if clamped_duration is not None
                    else self.calculate_green_duration(target)
                )
                self._current_duration = new_dur
                self._time_remaining = new_dur
                self._manual_target_direction = None
                self._manual_hold_seconds = None
                self._last_reason = f"Manual override extended for {target}"
            elif self._phase == SignalPhase.GREEN:
                # Force immediate safe YELLOW transition (never direct green-to-green!)
                prev_dir = self._active_direction
                self._pending_next_direction = target
                self._phase = SignalPhase.YELLOW
                self._signal_states = self.safety_manager.single_active_state(
                    prev_dir or self.directions[0], "YELLOW"
                )
                self._current_duration = float(self.yellow_seconds)
                self._time_remaining = float(self.yellow_seconds)
                self._last_reason = f"Safe transition for manual override to {target}"
                self._record_transition(
                    from_direction=prev_dir,
                    to_direction=prev_dir,
                    from_phase=SignalPhase.GREEN.value,
                    to_phase=SignalPhase.YELLOW.value,
                    duration=self._current_duration,
                    reason=self._last_reason,
                    wait_time_at_switch=0.0,
                )
            else:
                # Already in YELLOW or ALL_RED: simply aim pending next at target
                self._pending_next_direction = target

            return self.get_status()

    def trigger_safe_stop(self, reason: str = "Manual safe-stop activated") -> dict[str, Any]:
        """Immediately halt simulation traffic by setting all signals to RED."""
        with self._lock:
            prev_phase = self._phase
            prev_dir = self._active_direction
            self._phase = SignalPhase.SAFE_STOP
            self._mode = "SAFE_STOP"
            self.safety_manager.safe_stop_active = True
            self._manual_target_direction = None
            self._pending_next_direction = None
            self._signal_states = self.safety_manager.all_red_state()
            self._current_duration = 0.0
            self._time_remaining = 0.0
            self._last_reason = reason
            self._record_transition(
                from_direction=prev_dir,
                to_direction=None,
                from_phase=prev_phase.value,
                to_phase=SignalPhase.SAFE_STOP.value,
                duration=0.0,
                reason=reason,
                wait_time_at_switch=0.0,
            )
            return self.get_status()

    def resume_adaptive(self) -> dict[str, Any]:
        """Resume fair adaptive scheduling safely via an all-red clearance interval."""
        with self._lock:
            prev_phase = self._phase
            self._mode = "ADAPTIVE"
            self.safety_manager.safe_stop_active = False
            self._manual_target_direction = None
            self._manual_hold_seconds = None
            if prev_phase == SignalPhase.SAFE_STOP:
                next_dir, reason = self.select_next_direction(exclude_current=False)
                self._pending_next_direction = next_dir
                self._last_reason = f"Resuming adaptive mode -> {next_dir} ({reason})"
                self._phase = SignalPhase.ALL_RED
                self._signal_states = self.safety_manager.all_red_state()
                self._current_duration = float(self.all_red_seconds)
                self._time_remaining = float(self.all_red_seconds)
                self._record_transition(
                    from_direction=None,
                    to_direction=None,
                    from_phase=SignalPhase.SAFE_STOP.value,
                    to_phase=SignalPhase.ALL_RED.value,
                    duration=self._current_duration,
                    reason=self._last_reason,
                    wait_time_at_switch=0.0,
                )
            return self.get_status()

    def get_upcoming_phases(self) -> list[dict[str, Any]]:
        """Return ordered preview of upcoming signal phases."""
        with self._lock:
            if self._phase == SignalPhase.SAFE_STOP:
                return []
            scores = self.compute_priority_scores(self._last_density)
            overdue = set(self.waiting_manager.get_overdue_directions())
            waits = self.waiting_manager.get_current_waits()

            remaining_dirs = [d for d in self.directions if d != self._active_direction]
            remaining_dirs.sort(
                key=lambda d: (
                    1 if d == self._pending_next_direction else 0,
                    1 if d in overdue else 0,
                    scores.get(d, 0.0),
                    waits.get(d, 0.0),
                ),
                reverse=True,
            )

            phases: list[dict[str, Any]] = []
            for idx, d in enumerate(remaining_dirs):
                est_green = self.calculate_green_duration(d)
                phases.append(
                    {
                        "order": idx + 1,
                        "direction": d,
                        "estimated_green_seconds": est_green,
                        "priority_score": scores.get(d, 0.0),
                        "waiting_seconds": waits.get(d, 0.0),
                        "overdue": d in overdue,
                    }
                )
            return phases

    def get_signal_states(self) -> dict[str, str]:
        with self._lock:
            return dict(self._signal_states)

    def get_active_direction(self) -> Optional[str]:
        with self._lock:
            if self._phase in (SignalPhase.GREEN, SignalPhase.YELLOW):
                return self._active_direction
            return None

    def get_status(self) -> dict[str, Any]:
        with self._lock:
            waits = self.waiting_manager.get_summary()
            return {
                "simulation_only": True,
                "mode": self._mode,
                "phase": self._phase.value,
                "active_direction": self._active_direction,
                "green_direction": self._active_green_dir(),
                "signal_states": dict(self._signal_states),
                "current_duration": round(self._current_duration, 1),
                "remaining_seconds": round(max(0.0, self._time_remaining), 1),
                "last_reason": self._last_reason,
                "safe_stop_active": self._phase == SignalPhase.SAFE_STOP,
                "safety_verified": self.safety_manager.is_safe_state(self._signal_states),
                "priority_scores": dict(self._phase_scores),
                "upcoming_phases": self.get_upcoming_phases(),
                "waiting": waits,
                "green_allocation_seconds": {
                    d: round(v, 1) for d, v in self._total_green_allocated.items()
                },
                "green_cycles": dict(self._green_cycles),
                "config": {
                    "min_green_seconds": self.min_green_seconds,
                    "max_green_seconds": self.max_green_seconds,
                    "yellow_seconds": self.yellow_seconds,
                    "all_red_seconds": self.all_red_seconds,
                    "max_wait_seconds": self.waiting_manager.max_wait_seconds,
                    "weight_density": self.weight_density,
                    "weight_waiting_count": self.weight_waiting_count,
                    "weight_waiting_time": self.weight_waiting_time,
                },
                "recent_history": self._recent_history[:15],
            }
