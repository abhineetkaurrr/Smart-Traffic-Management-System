"""Vehicle tracking and duplicate-free counting module.

Provides:
- Deterministic IoU + centroid tracker for detections without native IDs.
- Pass-through deduplication when Ultralytics ByteTrack supplies persistent IDs.
- Thread-safe cumulative counts by vehicle category and traffic direction.
"""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass, field
from typing import Iterable, Optional, Sequence

from config import Config

BBox = tuple[float, float, float, float]


def compute_iou(box_a: BBox, box_b: BBox) -> float:
    """Compute Intersection-over-Union between two (x1, y1, x2, y2) boxes."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def box_center(box: BBox) -> tuple[float, float]:
    """Return center point (cx, cy) of bounding box."""
    return ((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0)


def box_anchor(box: BBox) -> tuple[float, float]:
    """Return bottom-center (ground contact) point of bounding box."""
    return ((box[0] + box[2]) / 2.0, box[3])


@dataclass
class TrackedVehicle:
    """State of an individual tracked vehicle across frames."""

    track_id: int
    class_id: int
    class_name: str
    confidence: float
    bbox: BBox
    direction: Optional[str] = None
    frames_seen: int = 1
    disappeared: int = 0
    counted: bool = False
    counted_directions: set[str] = field(default_factory=set)

    @property
    def center(self) -> tuple[float, float]:
        return box_center(self.bbox)

    @property
    def anchor(self) -> tuple[float, float]:
        return box_anchor(self.bbox)

    def to_dict(self) -> dict:
        x1, y1, x2, y2 = self.bbox
        return {
            "track_id": self.track_id,
            "class_id": self.class_id,
            "class_name": self.class_name,
            "confidence": round(float(self.confidence), 3),
            "bbox": [round(float(x1), 1), round(float(y1), 1), round(float(x2), 1), round(float(y2), 1)],
            "center": [round(self.center[0], 1), round(self.center[1], 1)],
            "direction": self.direction,
            "frames_seen": self.frames_seen,
        }


class VehicleTracker:
    """Tracks vehicles across video frames and prevents duplicate counting."""

    def __init__(
        self,
        max_disappeared: int = 15,
        iou_threshold: float = 0.25,
        max_distance: float = 120.0,
        min_confirm_frames: int = 1,
        directions: Sequence[str] = Config.DIRECTIONS,
    ) -> None:
        self.max_disappeared = max(1, int(max_disappeared))
        self.iou_threshold = float(iou_threshold)
        self.max_distance = float(max_distance)
        self.min_confirm_frames = max(1, int(min_confirm_frames))
        self.directions = tuple(directions)

        self._lock = threading.RLock()
        self._next_id = 1
        self._tracks: dict[int, TrackedVehicle] = {}
        self._counted_ids: set[int] = set()
        self._counted_dir_pairs: set[tuple[int, str]] = set()
        self._category_counts: dict[str, int] = {
            name: 0 for name in Config.VEHICLE_CLASSES.values()
        }
        self._direction_counts: dict[str, int] = {d: 0 for d in self.directions}
        self._total_detected: int = 0

    def reset(self) -> None:
        """Reset all active tracks and cumulative counters."""
        with self._lock:
            self._next_id = 1
            self._tracks.clear()
            self._counted_ids.clear()
            self._counted_dir_pairs.clear()
            self._category_counts = {
                name: 0 for name in Config.VEHICLE_CLASSES.values()
            }
            self._direction_counts = {d: 0 for d in self.directions}
            self._total_detected = 0

    def _record_count(self, vehicle: TrackedVehicle) -> None:
        """Count a confirmed vehicle once globally and once per direction."""
        if vehicle.frames_seen < self.min_confirm_frames:
            return
        if vehicle.track_id not in self._counted_ids:
            self._counted_ids.add(vehicle.track_id)
            vehicle.counted = True
            self._total_detected += 1
            self._category_counts[vehicle.class_name] = (
                self._category_counts.get(vehicle.class_name, 0) + 1
            )
        if vehicle.direction and vehicle.direction in self._direction_counts:
            pair = (vehicle.track_id, vehicle.direction)
            if pair not in self._counted_dir_pairs:
                self._counted_dir_pairs.add(pair)
                vehicle.counted_directions.add(vehicle.direction)
                self._direction_counts[vehicle.direction] += 1

    def update(
        self,
        detections: Iterable[dict],
        direction_assignments: Optional[Sequence[Optional[str]]] = None,
    ) -> list[TrackedVehicle]:
        """Update tracks with detections from the current frame.

        Each detection dict expects: class_id, class_name, confidence, bbox.
        Optional key: track_id (when provided by Ultralytics ByteTrack).
        """
        det_list = list(detections)
        with self._lock:
            has_external_ids = det_list and all(
                d.get("track_id") is not None for d in det_list
            )
            if has_external_ids:
                return self._update_external_ids(det_list, direction_assignments)
            return self._update_iou_centroid(det_list, direction_assignments)

    def _update_external_ids(
        self,
        det_list: list[dict],
        direction_assignments: Optional[Sequence[Optional[str]]],
    ) -> list[TrackedVehicle]:
        """Sync tracker state with persistent IDs produced by ByteTrack."""
        seen_ids: set[int] = set()
        active: list[TrackedVehicle] = []

        for idx, det in enumerate(det_list):
            tid = int(det["track_id"])
            direction = (
                direction_assignments[idx]
                if direction_assignments is not None and idx < len(direction_assignments)
                else det.get("direction")
            )
            seen_ids.add(tid)

            if tid in self._tracks:
                v = self._tracks[tid]
                v.bbox = tuple(det["bbox"])  # type: ignore[assignment]
                v.confidence = float(det["confidence"])
                v.class_id = int(det["class_id"])
                v.class_name = str(det["class_name"])
                v.disappeared = 0
                v.frames_seen += 1
                if direction:
                    v.direction = direction
            else:
                v = TrackedVehicle(
                    track_id=tid,
                    class_id=int(det["class_id"]),
                    class_name=str(det["class_name"]),
                    confidence=float(det["confidence"]),
                    bbox=tuple(det["bbox"]),  # type: ignore[assignment]
                    direction=direction,
                )
                self._tracks[tid] = v
                self._next_id = max(self._next_id, tid + 1)

            self._record_count(v)
            active.append(v)

        stale_ids = []
        for tid, v in self._tracks.items():
            if tid not in seen_ids:
                v.disappeared += 1
                if v.disappeared > self.max_disappeared:
                    stale_ids.append(tid)
        for tid in stale_ids:
            del self._tracks[tid]

        return active

    def _update_iou_centroid(
        self,
        det_list: list[dict],
        direction_assignments: Optional[Sequence[Optional[str]]],
    ) -> list[TrackedVehicle]:
        """Associate detections to existing tracks via IoU with centroid fallback."""
        if not det_list:
            stale = []
            for tid, v in self._tracks.items():
                v.disappeared += 1
                if v.disappeared > self.max_disappeared:
                    stale.append(tid)
            for tid in stale:
                del self._tracks[tid]
            return []

        track_ids = list(self._tracks.keys())
        matched_tracks: set[int] = set()
        matched_dets: set[int] = set()

        # Build candidate score pairs (higher IoU or closer centroid is better)
        candidates: list[tuple[float, int, int]] = []
        for tid in track_ids:
            existing = self._tracks[tid]
            ex_cx, ex_cy = existing.center
            for det_idx, det in enumerate(det_list):
                det_box = tuple(det["bbox"])
                iou = compute_iou(existing.bbox, det_box)  # type: ignore[arg-type]
                dcx, dcy = box_center(det_box)  # type: ignore[arg-type]
                dist = math.hypot(ex_cx - dcx, ex_cy - dcy)
                if iou >= self.iou_threshold:
                    score = 1.0 + iou
                    candidates.append((score, tid, det_idx))
                elif dist <= self.max_distance and existing.class_id == int(det["class_id"]):
                    score = max(0.01, 1.0 - (dist / self.max_distance))
                    candidates.append((score, tid, det_idx))

        candidates.sort(key=lambda item: item[0], reverse=True)
        for _, tid, det_idx in candidates:
            if tid in matched_tracks or det_idx in matched_dets:
                continue
            matched_tracks.add(tid)
            matched_dets.add(det_idx)

            det = det_list[det_idx]
            direction = (
                direction_assignments[det_idx]
                if direction_assignments is not None and det_idx < len(direction_assignments)
                else det.get("direction")
            )
            v = self._tracks[tid]
            v.bbox = tuple(det["bbox"])  # type: ignore[assignment]
            v.confidence = float(det["confidence"])
            v.class_id = int(det["class_id"])
            v.class_name = str(det["class_name"])
            v.disappeared = 0
            v.frames_seen += 1
            if direction:
                v.direction = direction
            self._record_count(v)

        # Register unmatched detections as new tracks
        for det_idx, det in enumerate(det_list):
            if det_idx in matched_dets:
                continue
            tid = self._next_id
            self._next_id += 1
            direction = (
                direction_assignments[det_idx]
                if direction_assignments is not None and det_idx < len(direction_assignments)
                else det.get("direction")
            )
            v = TrackedVehicle(
                track_id=tid,
                class_id=int(det["class_id"]),
                class_name=str(det["class_name"]),
                confidence=float(det["confidence"]),
                bbox=tuple(det["bbox"]),  # type: ignore[assignment]
                direction=direction,
            )
            self._tracks[tid] = v
            self._record_count(v)

        # Age unmatched tracks
        stale = []
        for tid in track_ids:
            if tid not in matched_tracks:
                self._tracks[tid].disappeared += 1
                if self._tracks[tid].disappeared > self.max_disappeared:
                    stale.append(tid)
        for tid in stale:
            del self._tracks[tid]

        return [v for v in self._tracks.values() if v.disappeared == 0]

    def get_active_vehicles(self) -> list[TrackedVehicle]:
        """Return currently visible vehicles."""
        with self._lock:
            return [v for v in self._tracks.values() if v.disappeared == 0]

    def get_active_direction_counts(self) -> dict[str, int]:
        """Return count of currently visible vehicles per direction."""
        with self._lock:
            counts = {d: 0 for d in self.directions}
            for v in self._tracks.values():
                if v.disappeared == 0 and v.direction in counts:
                    counts[v.direction] += 1
            return counts

    def get_summary(self) -> dict:
        """Return snapshot of cumulative and active tracking statistics."""
        with self._lock:
            active = [v for v in self._tracks.values() if v.disappeared == 0]
            active_by_dir = {d: 0 for d in self.directions}
            active_by_cat = {name: 0 for name in Config.VEHICLE_CLASSES.values()}
            for v in active:
                if v.direction in active_by_dir:
                    active_by_dir[v.direction] += 1
                if v.class_name in active_by_cat:
                    active_by_cat[v.class_name] += 1

            return {
                "total_detected": self._total_detected,
                "currently_tracked": len(active),
                "category_counts": dict(self._category_counts),
                "active_category_counts": active_by_cat,
                "direction_counts": dict(self._direction_counts),
                "active_direction_counts": active_by_dir,
            }
