"""Configurable lane ROI management and point-in-polygon direction assignment."""

from __future__ import annotations

import copy
import threading
from typing import Optional, Sequence

from config import Config

# Normalized ROI polygon presets (coordinates in [0.0, 1.0]) so layouts adapt
# cleanly to any camera resolution or perspective.
LANE_PRESETS: dict[str, dict[str, list[list[float]]]] = {
    "four_way_intersection": {
        "NORTH": [[0.38, 0.00], [0.62, 0.00], [0.62, 0.36], [0.38, 0.36]],
        "SOUTH": [[0.38, 0.64], [0.62, 0.64], [0.62, 1.00], [0.38, 1.00]],
        "EAST": [[0.64, 0.34], [1.00, 0.34], [1.00, 0.66], [0.64, 0.66]],
        "WEST": [[0.00, 0.34], [0.36, 0.34], [0.36, 0.66], [0.00, 0.66]],
    },
    "split_quadrants": {
        "NORTH": [[0.00, 0.00], [0.50, 0.00], [0.50, 0.50], [0.00, 0.50]],
        "EAST": [[0.50, 0.00], [1.00, 0.00], [1.00, 0.50], [0.50, 0.50]],
        "SOUTH": [[0.50, 0.50], [1.00, 0.50], [1.00, 1.00], [0.50, 1.00]],
        "WEST": [[0.00, 0.50], [0.50, 0.50], [0.50, 1.00], [0.00, 1.00]],
    },
    "top_down": {
        "NORTH": [[0.40, 0.00], [0.60, 0.00], [0.56, 0.38], [0.44, 0.38]],
        "SOUTH": [[0.44, 0.62], [0.56, 0.62], [0.60, 1.00], [0.40, 1.00]],
        "EAST": [[0.62, 0.38], [1.00, 0.35], [1.00, 0.65], [0.62, 0.62]],
        "WEST": [[0.00, 0.35], [0.38, 0.38], [0.38, 0.62], [0.00, 0.65]],
    },
    "single_road_vertical": {
        "NORTH": [[0.15, 0.00], [0.50, 0.00], [0.50, 0.50], [0.05, 0.50]],
        "SOUTH": [[0.50, 0.50], [0.95, 0.50], [0.95, 1.00], [0.50, 1.00]],
        "EAST": [[0.50, 0.00], [0.85, 0.00], [0.95, 0.50], [0.50, 0.50]],
        "WEST": [[0.05, 0.50], [0.50, 0.50], [0.50, 1.00], [0.05, 1.00]],
    },
}


def point_in_polygon(x: float, y: float, polygon: Sequence[Sequence[float]]) -> bool:
    """Determine whether point (x, y) lies inside or on a polygon (ray casting)."""
    n = len(polygon)
    if n < 3:
        return False
    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = float(polygon[i][0]), float(polygon[i][1])
        xj, yj = float(polygon[j][0]), float(polygon[j][1])
        intersects = ((yi > y) != (yj > y)) and (
            x < (xj - xi) * (y - yi) / ((yj - yi) + 1e-12) + xi
        )
        if intersects:
            inside = not inside
        j = i
    return inside


def _polygon_centroid(polygon: Sequence[Sequence[float]]) -> tuple[float, float]:
    xs = [float(p[0]) for p in polygon]
    ys = [float(p[1]) for p in polygon]
    return (sum(xs) / len(xs), sum(ys) / len(ys))


class LaneManager:
    """Maps detected vehicle positions to configured intersection directions."""

    def __init__(
        self,
        preset: str = Config.DEFAULT_LANE_PRESET,
        custom_polygons: Optional[dict[str, list[list[float]]]] = None,
        directions: Sequence[str] = Config.DIRECTIONS,
    ) -> None:
        self.directions = tuple(directions)
        self._lock = threading.RLock()
        self._preset = preset if preset in LANE_PRESETS else "four_way_intersection"
        if custom_polygons:
            self._polygons = self._validate_polygons(custom_polygons)
            self._preset = "custom"
        else:
            self._polygons = copy.deepcopy(LANE_PRESETS[self._preset])

    @staticmethod
    def _validate_polygons(
        polygons: dict[str, list[list[float]]],
    ) -> dict[str, list[list[float]]]:
        validated: dict[str, list[list[float]]] = {}
        for direction in Config.DIRECTIONS:
            pts = polygons.get(direction) or LANE_PRESETS["four_way_intersection"][direction]
            if not isinstance(pts, list) or len(pts) < 3:
                raise ValueError(f"Polygon for {direction} must have at least 3 vertices.")
            clean_pts: list[list[float]] = []
            for p in pts:
                if len(p) != 2:
                    raise ValueError(f"Invalid vertex {p} for {direction}.")
                nx = max(0.0, min(1.0, float(p[0])))
                ny = max(0.0, min(1.0, float(p[1])))
                clean_pts.append([round(nx, 4), round(ny, 4)])
            validated[direction] = clean_pts
        return validated

    @property
    def preset(self) -> str:
        with self._lock:
            return self._preset

    def set_preset(self, preset_name: str) -> dict[str, list[list[float]]]:
        """Switch ROI configuration to a named camera-perspective preset."""
        if preset_name not in LANE_PRESETS:
            raise ValueError(
                f"Unknown lane preset '{preset_name}'. "
                f"Available: {', '.join(LANE_PRESETS.keys())}"
            )
        with self._lock:
            self._preset = preset_name
            self._polygons = copy.deepcopy(LANE_PRESETS[preset_name])
            return copy.deepcopy(self._polygons)

    def set_custom_polygons(
        self, polygons: dict[str, list[list[float]]]
    ) -> dict[str, list[list[float]]]:
        """Apply custom normalized ROI polygons."""
        validated = self._validate_polygons(polygons)
        with self._lock:
            self._polygons = validated
            self._preset = "custom"
            return copy.deepcopy(self._polygons)

    def get_normalized_polygons(self) -> dict[str, list[list[float]]]:
        with self._lock:
            return copy.deepcopy(self._polygons)

    def get_pixel_polygons(
        self, frame_width: int, frame_height: int
    ) -> dict[str, list[tuple[int, int]]]:
        """Convert normalized ROI polygons to integer pixel coordinates."""
        with self._lock:
            result: dict[str, list[tuple[int, int]]] = {}
            for direction, pts in self._polygons.items():
                result[direction] = [
                    (int(round(px * frame_width)), int(round(py * frame_height)))
                    for px, py in pts
                ]
            return result

    def assign_direction(
        self,
        x: float,
        y: float,
        frame_width: float,
        frame_height: float,
        fallback_nearest: bool = True,
    ) -> Optional[str]:
        """Assign pixel coordinate (x, y) to one of the four intersection directions."""
        if frame_width <= 0 or frame_height <= 0:
            return None
        nx = max(0.0, min(1.0, float(x) / float(frame_width)))
        ny = max(0.0, min(1.0, float(y) / float(frame_height)))

        with self._lock:
            for direction in self.directions:
                poly = self._polygons.get(direction)
                if poly and point_in_polygon(nx, ny, poly):
                    return direction

            if not fallback_nearest:
                return None

            # Vehicles passing through the central conflict box fall back to
            # the nearest approach ROI centroid so none are dropped silently.
            best_dir: Optional[str] = None
            best_dist = float("inf")
            for direction in self.directions:
                poly = self._polygons.get(direction)
                if not poly:
                    continue
                cx, cy = _polygon_centroid(poly)
                dist = (nx - cx) ** 2 + (ny - cy) ** 2
                if dist < best_dist:
                    best_dist = dist
                    best_dir = direction
            return best_dir

    def get_config(self) -> dict:
        with self._lock:
            return {
                "preset": self._preset,
                "available_presets": list(LANE_PRESETS.keys()),
                "polygons": copy.deepcopy(self._polygons),
            }
