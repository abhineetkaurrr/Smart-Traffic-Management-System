"""Synthetic four-way intersection simulator for Demo Mode.

Clearly labeled as simulation — never masquerades as live YOLOv8 inference.
Generates moving vehicles obeying actual SignalController states so users can
experience adaptive scheduling, queue buildup, waiting-time fairness, and
safe-stop controls without a webcam or sample video file.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Mapping

import cv2
import numpy as np

from config import Config

VEHICLE_SPECS: list[tuple[str, int, float, tuple[int, int], tuple[int, int, int]]] = [
    # (class_name, coco_id, probability, (length, width), BGR color)
    ("car", 2, 0.62, (34, 18), (246, 130, 59)),
    ("motorcycle", 3, 0.18, (20, 10), (11, 158, 245)),
    ("bus", 5, 0.10, (54, 22), (129, 185, 16)),
    ("truck", 7, 0.10, (48, 22), (94, 63, 244)),
]


@dataclass
class SimVehicle:
    """Single simulated vehicle approaching or crossing the intersection."""

    vid: int
    direction: str  # Origin approach: NORTH | SOUTH | EAST | WEST
    class_name: str
    class_id: int
    x: float
    y: float
    vx: float
    vy: float
    length: int
    width: int
    color: tuple[int, int, int]
    speed: float
    has_crossed: bool = False
    waiting: bool = False

    def bbox(self) -> tuple[float, float, float, float]:
        if self.direction in ("NORTH", "SOUTH"):
            half_w = self.width / 2.0
            half_l = self.length / 2.0
        else:
            half_w = self.length / 2.0
            half_l = self.width / 2.0
        return (self.x - half_w, self.y - half_l, self.x + half_w, self.y + half_l)


class IntersectionSimulator:
    """OpenCV-rendered 4-way intersection with signal-obeying synthetic traffic."""

    def __init__(self, width: int = 960, height: int = 540, seed: int = 42) -> None:
        self.width = width
        self.height = height
        self.cx = width // 2
        self.cy = height // 2
        self.road_half = 86
        self.lane_offset = 36
        self.stop_margin = 104
        self._rng = random.Random(seed)
        self._vehicles: list[SimVehicle] = []
        self._next_id = 1
        self._spawn_timer = {d: 0.0 for d in Config.DIRECTIONS}
        # Deliberately asymmetric arrival rates so adaptive controller shines
        self._spawn_rates = {
            "NORTH": 1.7,
            "EAST": 2.9,
            "SOUTH": 1.3,
            "WEST": 4.2,
        }
        self._elapsed = 0.0
        self.reset()

    def reset(self) -> None:
        self._vehicles.clear()
        self._next_id = 1
        self._elapsed = 0.0
        self._spawn_timer = {d: 0.0 for d in Config.DIRECTIONS}
        # Seed initial vehicles so the intersection feels alive immediately
        for d, count in (("NORTH", 4), ("EAST", 2), ("SOUTH", 5), ("WEST", 1)):
            for i in range(count):
                self._spawn_vehicle(d, queue_slot=i)

    def _pick_spec(self) -> tuple[str, int, tuple[int, int], tuple[int, int, int]]:
        r = self._rng.random()
        acc = 0.0
        for name, cid, prob, dims, color in VEHICLE_SPECS:
            acc += prob
            if r <= acc:
                return name, cid, dims, color
        return VEHICLE_SPECS[0][0], VEHICLE_SPECS[0][1], VEHICLE_SPECS[0][3], VEHICLE_SPECS[0][4]

    def _spawn_vehicle(self, direction: str, queue_slot: int | None = None) -> None:
        existing_in_lane = [
            v for v in self._vehicles if v.direction == direction and not v.has_crossed
        ]
        if len(existing_in_lane) >= 12:
            return

        class_name, class_id, (length, width), color = self._pick_spec()
        speed = self._rng.uniform(76.0, 102.0)
        gap = 54.0 if queue_slot is not None else 0.0

        if direction == "NORTH":
            x = self.cx - self.lane_offset
            y = (
                self.cy - self.stop_margin - 26 - queue_slot * gap
                if queue_slot is not None
                else -35.0
            )
            vx, vy = 0.0, speed
        elif direction == "SOUTH":
            x = self.cx + self.lane_offset
            y = (
                self.cy + self.stop_margin + 26 + queue_slot * gap
                if queue_slot is not None
                else self.height + 35.0
            )
            vx, vy = 0.0, -speed
        elif direction == "WEST":
            x = (
                self.cx - self.stop_margin - 26 - queue_slot * gap
                if queue_slot is not None
                else -35.0
            )
            y = self.cy + self.lane_offset
            vx, vy = speed, 0.0
        else:  # EAST
            x = (
                self.cx + self.stop_margin + 26 + queue_slot * gap
                if queue_slot is not None
                else self.width + 35.0
            )
            y = self.cy - self.lane_offset
            vx, vy = -speed, 0.0

        # Avoid spawning directly on top of another vehicle
        for other in existing_in_lane:
            if abs(other.x - x) < 42 and abs(other.y - y) < 42:
                return

        self._vehicles.append(
            SimVehicle(
                vid=self._next_id,
                direction=direction,
                class_name=class_name,
                class_id=class_id,
                x=x,
                y=y,
                vx=vx,
                vy=vy,
                length=length,
                width=width,
                color=color,
                speed=speed,
            )
        )
        self._next_id += 1

    def step(
        self, dt: float, signal_states: Mapping[str, str]
    ) -> tuple[np.ndarray, list[dict], dict[str, int]]:
        """Advance vehicle simulation and render the annotated OpenCV frame."""
        dt = max(0.01, min(0.15, float(dt)))
        self._elapsed += dt

        # Slowly oscillate arrival intensity for realistic ebb and flow
        wave = 0.8 + 0.35 * np.sin(self._elapsed / 18.0)
        for d in Config.DIRECTIONS:
            self._spawn_timer[d] += dt
            interval = self._spawn_rates[d] * (wave if d in ("NORTH", "EAST") else (1.5 - wave * 0.5))
            if self._spawn_timer[d] >= max(0.9, interval):
                self._spawn_timer[d] = 0.0
                self._spawn_vehicle(d)

        # Group by origin lane to prevent overlapping queues
        for d in Config.DIRECTIONS:
            sig = signal_states.get(d, "RED")
            lane_vehicles = [v for v in self._vehicles if v.direction == d]

            if d == "NORTH":
                lane_vehicles.sort(key=lambda v: v.y, reverse=True)
                stop_line = self.cy - self.stop_margin
            elif d == "SOUTH":
                lane_vehicles.sort(key=lambda v: v.y)
                stop_line = self.cy + self.stop_margin
            elif d == "WEST":
                lane_vehicles.sort(key=lambda v: v.x, reverse=True)
                stop_line = self.cx - self.stop_margin
            else:  # EAST
                lane_vehicles.sort(key=lambda v: v.x)
                stop_line = self.cx + self.stop_margin

            lead: SimVehicle | None = None
            for v in lane_vehicles:
                should_stop = False
                half_len = v.length / 2.0

                if not v.has_crossed:
                    if sig != "GREEN":
                        if d == "NORTH" and v.y + half_len >= stop_line - 6 and v.y < stop_line + 12:
                            should_stop = True
                        elif d == "SOUTH" and v.y - half_len <= stop_line + 6 and v.y > stop_line - 12:
                            should_stop = True
                        elif d == "WEST" and v.x + half_len >= stop_line - 6 and v.x < stop_line + 12:
                            should_stop = True
                        elif d == "EAST" and v.x - half_len <= stop_line + 6 and v.x > stop_line - 12:
                            should_stop = True

                    # Queue spacing behind leading vehicle
                    if lead is not None and not should_stop:
                        min_gap = half_len + lead.length / 2.0 + 16.0
                        if d == "NORTH" and (lead.y - v.y) < min_gap:
                            should_stop = True
                        elif d == "SOUTH" and (v.y - lead.y) < min_gap:
                            should_stop = True
                        elif d == "WEST" and (lead.x - v.x) < min_gap:
                            should_stop = True
                        elif d == "EAST" and (v.x - lead.x) < min_gap:
                            should_stop = True

                v.waiting = should_stop
                if not should_stop:
                    v.x += v.vx * dt
                    v.y += v.vy * dt

                if not v.has_crossed:
                    if d == "NORTH" and v.y > stop_line + 12:
                        v.has_crossed = True
                    elif d == "SOUTH" and v.y < stop_line - 12:
                        v.has_crossed = True
                    elif d == "WEST" and v.x > stop_line + 12:
                        v.has_crossed = True
                    elif d == "EAST" and v.x < stop_line - 12:
                        v.has_crossed = True
                lead = v

        # Remove vehicles that exited frame
        self._vehicles = [
            v
            for v in self._vehicles
            if -80 <= v.x <= self.width + 80 and -80 <= v.y <= self.height + 80
        ]

        # Build detection dicts for approaching (un-crossed) vehicles plus waiting counts
        detections: list[dict] = []
        waiting_counts = {d: 0 for d in Config.DIRECTIONS}
        for v in self._vehicles:
            if not v.has_crossed:
                waiting_counts[v.direction] += 1
            detections.append(
                {
                    "track_id": v.vid,
                    "class_id": v.class_id,
                    "class_name": v.class_name,
                    "confidence": 1.0,  # Ground-truth synthetic object
                    "bbox": v.bbox(),
                    "direction": v.direction if not v.has_crossed else None,
                }
            )

        frame = self._render(signal_states, waiting_counts)
        return frame, detections, waiting_counts

    def _render(
        self, signal_states: Mapping[str, str], waiting_counts: Mapping[str, int]
    ) -> np.ndarray:
        canvas = np.full((self.height, self.width, 3), (36, 26, 17), dtype=np.uint8)
        cx, cy, rh = self.cx, self.cy, self.road_half

        # Subtle grass/block corners
        blocks = [
            (0, 0, cx - rh, cy - rh),
            (cx + rh, 0, self.width, cy - rh),
            (0, cy + rh, cx - rh, self.height),
            (cx + rh, cy + rh, self.width, self.height),
        ]
        for x1, y1, x2, y2 in blocks:
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (38, 28, 19), -1)
            cv2.rectangle(canvas, (x1 + 14, y1 + 14), (x2 - 14, y2 - 14), (48, 35, 24), 1)

        # Asphalt roads
        road_color = (56, 48, 42)
        cv2.rectangle(canvas, (cx - rh, 0), (cx + rh, self.height), road_color, -1)
        cv2.rectangle(canvas, (0, cy - rh), (self.width, cy + rh), road_color, -1)
        cv2.rectangle(canvas, (cx - rh, cy - rh), (cx + rh, cy + rh), (62, 54, 47), -1)

        # Curbs
        curb = (120, 108, 95)
        for x1, y1, x2, y2 in blocks:
            cv2.rectangle(canvas, (x1, y1), (x2, y2), curb, 2)

        # Center dashed yellow lane dividers
        divider = (60, 188, 238)
        for y in range(10, cy - rh - 10, 24):
            cv2.line(canvas, (cx, y), (cx, y + 12), divider, 2)
        for y in range(cy + rh + 10, self.height - 10, 24):
            cv2.line(canvas, (cx, y), (cx, y + 12), divider, 2)
        for x in range(10, cx - rh - 10, 24):
            cv2.line(canvas, (x, cy), (x + 12, cy), divider, 2)
        for x in range(cx + rh + 10, self.width - 10, 24):
            cv2.line(canvas, (x, cy), (x + 12, cy), divider, 2)

        # Crosswalks
        cw_color = (180, 185, 192)
        for offset in range(-rh + 12, rh - 10, 20):
            cv2.rectangle(canvas, (cx + offset, cy - rh - 10), (cx + offset + 10, cy - rh + 4), cw_color, -1)
            cv2.rectangle(canvas, (cx + offset, cy + rh - 4), (cx + offset + 10, cy + rh + 10), cw_color, -1)
            cv2.rectangle(canvas, (cx - rh - 10, cy + offset), (cx - rh + 4, cy + offset + 10), cw_color, -1)
            cv2.rectangle(canvas, (cx + rh - 4, cy + offset), (cx + rh + 10, cy + offset + 10), cw_color, -1)

        # Stop lines
        cv2.line(canvas, (cx - rh + 6, cy - self.stop_margin), (cx - 4, cy - self.stop_margin), (240, 240, 245), 3)
        cv2.line(canvas, (cx + 4, cy + self.stop_margin), (cx + rh - 6, cy + self.stop_margin), (240, 240, 245), 3)
        cv2.line(canvas, (cx - self.stop_margin, cy + 4), (cx - self.stop_margin, cy + rh - 6), (240, 240, 245), 3)
        cv2.line(canvas, (cx + self.stop_margin, cy - rh + 6), (cx + self.stop_margin, cy - 4), (240, 240, 245), 3)

        # Draw vehicles
        for v in self._vehicles:
            x1, y1, x2, y2 = (int(c) for c in v.bbox())
            cv2.rectangle(canvas, (x1, y1), (x2, y2), v.color, -1)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (245, 248, 250), 1)
            # Tag pill
            cv2.putText(
                canvas,
                f"#{v.vid}",
                (x1, max(44, y1 - 3)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.34,
                (226, 232, 240),
                1,
                cv2.LINE_AA,
            )

        # Draw signal heads and lane count badges
        sig_positions = {
            "NORTH": (cx - rh - 36, cy - rh - 36),
            "SOUTH": (cx + rh + 36, cy + rh + 36),
            "WEST": (cx - rh - 36, cy + rh + 36),
            "EAST": (cx + rh + 36, cy - rh - 36),
        }
        sig_colors = {
            "RED": (68, 68, 239),
            "YELLOW": (11, 158, 245),
            "GREEN": (94, 197, 34),
        }
        for d, (sx, sy) in sig_positions.items():
            state = signal_states.get(d, "RED")
            color = sig_colors.get(state, (68, 68, 239))
            cv2.rectangle(canvas, (sx - 20, sy - 20), (sx + 20, sy + 20), (20, 25, 36), -1)
            cv2.rectangle(canvas, (sx - 20, sy - 20), (sx + 20, sy + 20), color, 2)
            cv2.circle(canvas, (sx, sy), 10, color, -1)

            label = f"{d[0]}: {waiting_counts.get(d, 0)}"
            lx = sx - 24
            ly = sy + 36 if d in ("SOUTH", "WEST") else sy - 28
            cv2.putText(
                canvas,
                label,
                (lx, max(54, min(self.height - 12, ly))),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (241, 245, 249),
                1,
                cv2.LINE_AA,
            )

        # Clear HUD banner identifying synthetic simulation
        cv2.rectangle(canvas, (0, 0), (self.width, 34), (17, 24, 39), -1)
        cv2.circle(canvas, (16, 17), 5, (11, 158, 245), -1)
        cv2.putText(
            canvas,
            "DEMO SIMULATION - SYNTHETIC TRAFFIC (NOT YOLOv8 PREDICTIONS)",
            (28, 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (241, 245, 249),
            1,
            cv2.LINE_AA,
        )
        total_vis = len(self._vehicles)
        cv2.putText(
            canvas,
            f"Active Vehicles: {total_vis}",
            (self.width - 175, 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (203, 213, 225),
            1,
            cv2.LINE_AA,
        )
        return canvas
