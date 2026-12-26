"""SQLAlchemy ORM models for traffic detections, density, signals, and settings."""

from __future__ import annotations

from datetime import datetime, timezone
from sqlalchemy import Boolean, Column, DateTime, Float, Integer, String, Text
from sqlalchemy.orm import declarative_base

Base = declarative_base()


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class VehicleDetection(Base):
    """Periodic or per-image vehicle count snapshot by category and direction."""

    __tablename__ = "vehicle_detections"

    id = Column(Integer, primary_key=True, autoincrement=True)
    timestamp = Column(DateTime(timezone=True), default=utc_now, index=True, nullable=False)
    data_source = Column(String(32), nullable=False, default="simulation")  # yolov8 | simulation
    mode = Column(String(32), nullable=False, default="demo")  # demo | video | image | webcam
    total_vehicles = Column(Integer, nullable=False, default=0)
    cars = Column(Integer, nullable=False, default=0)
    motorcycles = Column(Integer, nullable=False, default=0)
    buses = Column(Integer, nullable=False, default=0)
    trucks = Column(Integer, nullable=False, default=0)
    north_count = Column(Integer, nullable=False, default=0)
    east_count = Column(Integer, nullable=False, default=0)
    south_count = Column(Integer, nullable=False, default=0)
    west_count = Column(Integer, nullable=False, default=0)
    fps = Column(Float, nullable=False, default=0.0)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "timestamp": self.timestamp.isoformat() if self.timestamp else None,
            "data_source": self.data_source,
            "mode": self.mode,
            "total_vehicles": self.total_vehicles,
            "cars": self.cars,
            "motorcycles": self.motorcycles,
            "buses": self.buses,
            "trucks": self.trucks,
            "north_count": self.north_count,
            "east_count": self.east_count,
            "south_count": self.south_count,
            "west_count": self.west_count,
            "fps": round(self.fps or 0.0, 2),
        }


class TrafficDensity(Base):
    """Lane-wise density percentages, congestion levels, and waiting statistics."""

    __tablename__ = "traffic_density"

    id = Column(Integer, primary_key=True, autoincrement=True)
    timestamp = Column(DateTime(timezone=True), default=utc_now, index=True, nullable=False)
    data_source = Column(String(32), nullable=False, default="simulation")
    direction = Column(String(16), nullable=False, index=True)
    vehicle_count = Column(Integer, nullable=False, default=0)
    density_percent = Column(Float, nullable=False, default=0.0)
    level = Column(String(16), nullable=False, default="LOW")
    waiting_time_seconds = Column(Float, nullable=False, default=0.0)
    avg_wait_seconds = Column(Float, nullable=False, default=0.0)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "timestamp": self.timestamp.isoformat() if self.timestamp else None,
            "data_source": self.data_source,
            "direction": self.direction,
            "vehicle_count": self.vehicle_count,
            "density_percent": round(self.density_percent, 1),
            "level": self.level,
            "waiting_time_seconds": round(self.waiting_time_seconds, 2),
            "avg_wait_seconds": round(self.avg_wait_seconds, 2),
        }


class SignalHistory(Base):
    """Audit log of every simulated traffic signal state transition."""

    __tablename__ = "signal_history"

    id = Column(Integer, primary_key=True, autoincrement=True)
    timestamp = Column(DateTime(timezone=True), default=utc_now, index=True, nullable=False)
    from_direction = Column(String(16), nullable=True)
    to_direction = Column(String(16), nullable=True, index=True)
    from_phase = Column(String(24), nullable=False)
    to_phase = Column(String(24), nullable=False)
    duration_seconds = Column(Float, nullable=False, default=0.0)
    mode = Column(String(24), nullable=False, default="ADAPTIVE")
    reason = Column(Text, nullable=True)
    wait_time_at_switch = Column(Float, nullable=False, default=0.0)
    signal_states_json = Column(Text, nullable=True)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "timestamp": self.timestamp.isoformat() if self.timestamp else None,
            "from_direction": self.from_direction,
            "to_direction": self.to_direction,
            "from_phase": self.from_phase,
            "to_phase": self.to_phase,
            "duration_seconds": round(self.duration_seconds, 1),
            "mode": self.mode,
            "reason": self.reason,
            "wait_time_at_switch": round(self.wait_time_at_switch, 2),
            "signal_states_json": self.signal_states_json,
        }


class SystemSettings(Base):
    """Persisted runtime configuration for detection, density, and signals."""

    __tablename__ = "system_settings"

    id = Column(Integer, primary_key=True, default=1)
    updated_at = Column(DateTime(timezone=True), default=utc_now, onupdate=utc_now)
    confidence_threshold = Column(Float, nullable=False, default=0.35)
    iou_threshold = Column(Float, nullable=False, default=0.45)
    lane_capacity = Column(Integer, nullable=False, default=15)
    density_low_threshold = Column(Float, nullable=False, default=25.0)
    density_medium_threshold = Column(Float, nullable=False, default=50.0)
    density_high_threshold = Column(Float, nullable=False, default=75.0)
    min_green_seconds = Column(Integer, nullable=False, default=10)
    max_green_seconds = Column(Integer, nullable=False, default=45)
    yellow_seconds = Column(Integer, nullable=False, default=3)
    all_red_seconds = Column(Integer, nullable=False, default=2)
    max_wait_seconds = Column(Integer, nullable=False, default=90)
    weight_density = Column(Float, nullable=False, default=0.45)
    weight_waiting_count = Column(Float, nullable=False, default=0.25)
    weight_waiting_time = Column(Float, nullable=False, default=0.30)
    lane_preset = Column(String(48), nullable=False, default="four_way_intersection")
    lane_polygons_json = Column(Text, nullable=True)
    device_preference = Column(String(16), nullable=False, default="auto")
    auto_download_model = Column(Boolean, nullable=False, default=True)

    def to_dict(self) -> dict:
        return {
            "confidence_threshold": self.confidence_threshold,
            "iou_threshold": self.iou_threshold,
            "lane_capacity": self.lane_capacity,
            "density_low_threshold": self.density_low_threshold,
            "density_medium_threshold": self.density_medium_threshold,
            "density_high_threshold": self.density_high_threshold,
            "min_green_seconds": self.min_green_seconds,
            "max_green_seconds": self.max_green_seconds,
            "yellow_seconds": self.yellow_seconds,
            "all_red_seconds": self.all_red_seconds,
            "max_wait_seconds": self.max_wait_seconds,
            "weight_density": self.weight_density,
            "weight_waiting_count": self.weight_waiting_count,
            "weight_waiting_time": self.weight_waiting_time,
            "lane_preset": self.lane_preset,
            "lane_polygons_json": self.lane_polygons_json,
            "device_preference": self.device_preference,
            "auto_download_model": self.auto_download_model,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
        }
