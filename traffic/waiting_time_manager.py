"""Per-direction waiting-time tracking to guarantee signal fairness."""

from __future__ import annotations

import threading
from typing import Mapping, Optional, Sequence

from config import Config


class WaitingTimeManager:
    """Tracks how long each traffic direction has waited without a green signal.

    Prevents starvation of low-density lanes by surfacing overdue directions
    whenever waiting time meets or exceeds `max_wait_seconds`.
    """

    def __init__(
        self,
        max_wait_seconds: float = Config.MAX_WAIT_SECONDS,
        directions: Sequence[str] = Config.DIRECTIONS,
    ) -> None:
        self.directions = tuple(directions)
        self.max_wait_seconds = max(10.0, float(max_wait_seconds))
        self._lock = threading.RLock()

        # Current continuous wait since last green ended (seconds)
        self._current_wait: dict[str, float] = {d: 0.0 for d in self.directions}
        # Historical wait durations recorded when a direction gets served green
        self._completed_waits: dict[str, list[float]] = {d: [] for d in self.directions}
        self._max_observed_wait: dict[str, float] = {d: 0.0 for d in self.directions}
        self._service_counts: dict[str, int] = {d: 0 for d in self.directions}
        self._waiting_vehicles: dict[str, int] = {d: 0 for d in self.directions}

    def set_max_wait(self, max_wait_seconds: float) -> None:
        with self._lock:
            self.max_wait_seconds = max(10.0, float(max_wait_seconds))

    def reset(self) -> None:
        with self._lock:
            self._current_wait = {d: 0.0 for d in self.directions}
            self._completed_waits = {d: [] for d in self.directions}
            self._max_observed_wait = {d: 0.0 for d in self.directions}
            self._service_counts = {d: 0 for d in self.directions}
            self._waiting_vehicles = {d: 0 for d in self.directions}

    def update(
        self,
        dt: float,
        active_green_direction: Optional[str],
        waiting_counts: Optional[Mapping[str, int]] = None,
        paused: bool = False,
    ) -> None:
        """Advance waiting timers for directions currently facing RED/YELLOW."""
        elapsed = max(0.0, float(dt))
        with self._lock:
            if waiting_counts is not None:
                for d in self.directions:
                    self._waiting_vehicles[d] = max(0, int(waiting_counts.get(d, 0)))

            if paused:
                return

            for d in self.directions:
                if d == active_green_direction:
                    self._current_wait[d] = 0.0
                else:
                    # Wait timer always advances for non-green lanes that have
                    # vehicles waiting, AND advances slowly even when count is 0
                    # so no lane is starved indefinitely on sparse camera views.
                    if self._waiting_vehicles[d] > 0:
                        self._current_wait[d] += elapsed
                    else:
                        self._current_wait[d] += elapsed * 0.25
                    if self._current_wait[d] > self._max_observed_wait[d]:
                        self._max_observed_wait[d] = self._current_wait[d]

    def mark_served(self, direction: str) -> float:
        """Record a direction receiving GREEN and reset its current wait timer."""
        with self._lock:
            waited = self._current_wait.get(direction, 0.0)
            if direction in self._completed_waits:
                self._completed_waits[direction].append(waited)
                # Keep history bounded
                if len(self._completed_waits[direction]) > 500:
                    self._completed_waits[direction] = self._completed_waits[direction][-500:]
                self._service_counts[direction] += 1
                if waited > self._max_observed_wait[direction]:
                    self._max_observed_wait[direction] = waited
                self._current_wait[direction] = 0.0
            return waited

    def get_current_waits(self) -> dict[str, float]:
        with self._lock:
            return {d: round(self._current_wait[d], 2) for d in self.directions}

    def get_waiting_counts(self) -> dict[str, int]:
        with self._lock:
            return dict(self._waiting_vehicles)

    def get_average_waits(self) -> dict[str, float]:
        with self._lock:
            result: dict[str, float] = {}
            for d in self.directions:
                samples = self._completed_waits[d]
                if samples:
                    result[d] = round(sum(samples) / len(samples), 2)
                else:
                    result[d] = round(self._current_wait[d], 2)
            return result

    def get_overdue_directions(self) -> list[str]:
        """Return directions waiting >= max_wait_seconds, sorted longest wait first."""
        with self._lock:
            overdue = [
                (d, self._current_wait[d])
                for d in self.directions
                if self._current_wait[d] >= self.max_wait_seconds
            ]
            overdue.sort(key=lambda item: item[1], reverse=True)
            return [d for d, _ in overdue]

    def get_summary(self) -> dict:
        with self._lock:
            return {
                "max_wait_seconds": self.max_wait_seconds,
                "current_wait_seconds": self.get_current_waits(),
                "average_wait_seconds": self.get_average_waits(),
                "max_observed_wait_seconds": {
                    d: round(self._max_observed_wait[d], 2) for d in self.directions
                },
                "waiting_vehicle_counts": dict(self._waiting_vehicles),
                "service_counts": dict(self._service_counts),
                "overdue_directions": self.get_overdue_directions(),
            }
