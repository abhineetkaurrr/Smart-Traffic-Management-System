"""Lane-wise traffic density estimation and congestion classification."""

from __future__ import annotations

import threading
from dataclasses import dataclass
from enum import Enum
from typing import Mapping, Optional, Sequence

from config import Config


class DensityLevel(str, Enum):
    """Congestion classification levels."""

    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


@dataclass
class LaneDensity:
    """Computed density snapshot for a single traffic direction."""

    direction: str
    vehicle_count: int
    capacity: int
    density_percent: float
    level: DensityLevel

    def to_dict(self) -> dict:
        return {
            "direction": self.direction,
            "vehicle_count": self.vehicle_count,
            "capacity": self.capacity,
            "density_percent": round(self.density_percent, 1),
            "level": self.level.value,
        }


class DensityEstimator:
    """Calculates per-direction and overall intersection traffic density."""

    def __init__(
        self,
        lane_capacity: int = Config.DEFAULT_LANE_CAPACITY,
        low_threshold: float = Config.DENSITY_LOW_THRESHOLD,
        medium_threshold: float = Config.DENSITY_MEDIUM_THRESHOLD,
        high_threshold: float = Config.DENSITY_HIGH_THRESHOLD,
        directions: Sequence[str] = Config.DIRECTIONS,
    ) -> None:
        self.directions = tuple(directions)
        self._lock = threading.RLock()
        self.lane_capacity = max(1, int(lane_capacity))
        self.low_threshold = float(low_threshold)
        self.medium_threshold = float(medium_threshold)
        self.high_threshold = float(high_threshold)
        self._validate_thresholds()

    def _validate_thresholds(self) -> None:
        if not (0.0 < self.low_threshold < self.medium_threshold < self.high_threshold <= 100.0):
            raise ValueError(
                "Density thresholds must satisfy 0 < low < medium < high <= 100."
            )

    def update_config(
        self,
        lane_capacity: Optional[int] = None,
        low_threshold: Optional[float] = None,
        medium_threshold: Optional[float] = None,
        high_threshold: Optional[float] = None,
    ) -> None:
        """Update lane capacity and classification thresholds safely."""
        with self._lock:
            cap = self.lane_capacity if lane_capacity is None else max(1, int(lane_capacity))
            low = self.low_threshold if low_threshold is None else float(low_threshold)
            med = self.medium_threshold if medium_threshold is None else float(medium_threshold)
            high = self.high_threshold if high_threshold is None else float(high_threshold)
            if not (0.0 < low < med < high <= 100.0):
                raise ValueError(
                    "Density thresholds must satisfy 0 < low < medium < high <= 100."
                )
            self.lane_capacity = cap
            self.low_threshold = low
            self.medium_threshold = med
            self.high_threshold = high

    def classify(self, density_percent: float) -> DensityLevel:
        """Classify a density percentage into LOW, MEDIUM, HIGH, or CRITICAL."""
        with self._lock:
            pct = max(0.0, float(density_percent))
            if pct < self.low_threshold:
                return DensityLevel.LOW
            if pct < self.medium_threshold:
                return DensityLevel.MEDIUM
            if pct < self.high_threshold:
                return DensityLevel.HIGH
            return DensityLevel.CRITICAL

    def estimate_lane(self, direction: str, vehicle_count: int) -> LaneDensity:
        """Calculate density for a single direction."""
        with self._lock:
            count = max(0, int(vehicle_count))
            pct = min(100.0, (count / self.lane_capacity) * 100.0)
            level = self.classify(pct)
            return LaneDensity(
                direction=direction,
                vehicle_count=count,
                capacity=self.lane_capacity,
                density_percent=pct,
                level=level,
            )

    def estimate_all(self, direction_counts: Mapping[str, int]) -> dict:
        """Compute density for all configured directions plus overall summary."""
        with self._lock:
            lanes: dict[str, LaneDensity] = {}
            total_vehicles = 0
            pct_sum = 0.0
            for d in self.directions:
                count = int(direction_counts.get(d, 0))
                ld = self.estimate_lane(d, count)
                lanes[d] = ld
                total_vehicles += count
                pct_sum += ld.density_percent

            overall_pct = pct_sum / len(self.directions) if self.directions else 0.0
            overall_level = self.classify(overall_pct)
            return {
                "lanes": {d: ld.to_dict() for d, ld in lanes.items()},
                "overall_density_percent": round(overall_pct, 1),
                "overall_level": overall_level.value,
                "total_vehicles": total_vehicles,
                "lane_capacity": self.lane_capacity,
                "thresholds": {
                    "low": self.low_threshold,
                    "medium": self.medium_threshold,
                    "high": self.high_threshold,
                },
            }
