"""Thread-safe SQLAlchemy database manager for SQLite storage."""

from __future__ import annotations

import json
import logging
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from typing import Any, Iterator, Mapping, Optional

from sqlalchemy import create_engine, event
from sqlalchemy.orm import Session, scoped_session, sessionmaker
from sqlalchemy.pool import StaticPool

from config import Config
from database.models import (
    Base,
    SignalHistory,
    SystemSettings,
    TrafficDensity,
    VehicleDetection,
)

logger = logging.getLogger(__name__)


class DatabaseManager:
    """Manages SQLite engine, schema creation, CRUD helpers, and analytics queries."""

    def __init__(self, database_uri: str = Config.SQLALCHEMY_DATABASE_URI) -> None:
        self.database_uri = database_uri
        engine_kwargs: dict[str, Any] = {"future": True}
        if database_uri.startswith("sqlite"):
            engine_kwargs["connect_args"] = {"check_same_thread": False}
            if ":memory:" in database_uri:
                engine_kwargs["poolclass"] = StaticPool

        self.engine = create_engine(database_uri, **engine_kwargs)
        if database_uri.startswith("sqlite"):
            @event.listens_for(self.engine, "connect")
            def _set_sqlite_pragma(dbapi_connection, _connection_record):
                cursor = dbapi_connection.cursor()
                cursor.execute("PRAGMA journal_mode=WAL;")
                cursor.execute("PRAGMA synchronous=NORMAL;")
                cursor.close()

        self._session_factory = sessionmaker(
            bind=self.engine, expire_on_commit=False, future=True
        )
        self.Session = scoped_session(self._session_factory)

    def init_db(self) -> None:
        """Create all database tables and seed default settings if missing."""
        Base.metadata.create_all(self.engine)
        with self.session_scope() as session:
            settings = session.get(SystemSettings, 1)
            if settings is None:
                settings = SystemSettings(
                    id=1,
                    confidence_threshold=Config.DEFAULT_CONFIDENCE_THRESHOLD,
                    iou_threshold=Config.DEFAULT_IOU_THRESHOLD,
                    lane_capacity=Config.DEFAULT_LANE_CAPACITY,
                    density_low_threshold=Config.DENSITY_LOW_THRESHOLD,
                    density_medium_threshold=Config.DENSITY_MEDIUM_THRESHOLD,
                    density_high_threshold=Config.DENSITY_HIGH_THRESHOLD,
                    min_green_seconds=Config.MIN_GREEN_SECONDS,
                    max_green_seconds=Config.MAX_GREEN_SECONDS,
                    yellow_seconds=Config.YELLOW_SECONDS,
                    all_red_seconds=Config.ALL_RED_SECONDS,
                    max_wait_seconds=Config.MAX_WAIT_SECONDS,
                    weight_density=Config.WEIGHT_DENSITY,
                    weight_waiting_count=Config.WEIGHT_WAITING_COUNT,
                    weight_waiting_time=Config.WEIGHT_WAITING_TIME,
                    lane_preset=Config.DEFAULT_LANE_PRESET,
                    device_preference=Config.DEVICE_PREFERENCE,
                    auto_download_model=Config.AUTO_DOWNLOAD_MODEL,
                )
                session.add(settings)
        logger.info("Database initialized (%s)", self.database_uri)

    @contextmanager
    def session_scope(self) -> Iterator[Session]:
        session = self.Session()
        try:
            yield session
            session.commit()
        except Exception:
            session.rollback()
            raise
        finally:
            self.Session.remove()

    def get_settings(self) -> dict[str, Any]:
        with self.session_scope() as session:
            settings = session.get(SystemSettings, 1)
            if settings is None:
                self.init_db()
                settings = session.get(SystemSettings, 1)
            return settings.to_dict() if settings else {}

    def update_settings(self, updates: Mapping[str, Any]) -> dict[str, Any]:
        allowed_fields = {
            "confidence_threshold",
            "iou_threshold",
            "lane_capacity",
            "density_low_threshold",
            "density_medium_threshold",
            "density_high_threshold",
            "min_green_seconds",
            "max_green_seconds",
            "yellow_seconds",
            "all_red_seconds",
            "max_wait_seconds",
            "weight_density",
            "weight_waiting_count",
            "weight_waiting_time",
            "lane_preset",
            "lane_polygons_json",
            "device_preference",
            "auto_download_model",
        }
        with self.session_scope() as session:
            settings = session.get(SystemSettings, 1)
            if settings is None:
                settings = SystemSettings(id=1)
                session.add(settings)
            for key, value in updates.items():
                if key in allowed_fields:
                    setattr(settings, key, value)
            session.flush()
            return settings.to_dict()

    def reset_settings(self) -> dict[str, Any]:
        return self.update_settings(
            {
                "confidence_threshold": Config.DEFAULT_CONFIDENCE_THRESHOLD,
                "iou_threshold": Config.DEFAULT_IOU_THRESHOLD,
                "lane_capacity": Config.DEFAULT_LANE_CAPACITY,
                "density_low_threshold": Config.DENSITY_LOW_THRESHOLD,
                "density_medium_threshold": Config.DENSITY_MEDIUM_THRESHOLD,
                "density_high_threshold": Config.DENSITY_HIGH_THRESHOLD,
                "min_green_seconds": Config.MIN_GREEN_SECONDS,
                "max_green_seconds": Config.MAX_GREEN_SECONDS,
                "yellow_seconds": Config.YELLOW_SECONDS,
                "all_red_seconds": Config.ALL_RED_SECONDS,
                "max_wait_seconds": Config.MAX_WAIT_SECONDS,
                "weight_density": Config.WEIGHT_DENSITY,
                "weight_waiting_count": Config.WEIGHT_WAITING_COUNT,
                "weight_waiting_time": Config.WEIGHT_WAITING_TIME,
                "lane_preset": Config.DEFAULT_LANE_PRESET,
                "lane_polygons_json": None,
                "device_preference": Config.DEVICE_PREFERENCE,
                "auto_download_model": Config.AUTO_DOWNLOAD_MODEL,
            }
        )

    def log_detection_snapshot(
        self,
        data_source: str,
        mode: str,
        category_counts: Mapping[str, int],
        direction_counts: Mapping[str, int],
        total_vehicles: int,
        fps: float = 0.0,
    ) -> None:
        with self.session_scope() as session:
            session.add(
                VehicleDetection(
                    data_source=data_source,
                    mode=mode,
                    total_vehicles=int(total_vehicles),
                    cars=int(category_counts.get("car", 0)),
                    motorcycles=int(category_counts.get("motorcycle", 0)),
                    buses=int(category_counts.get("bus", 0)),
                    trucks=int(category_counts.get("truck", 0)),
                    north_count=int(direction_counts.get("NORTH", 0)),
                    east_count=int(direction_counts.get("EAST", 0)),
                    south_count=int(direction_counts.get("SOUTH", 0)),
                    west_count=int(direction_counts.get("WEST", 0)),
                    fps=float(fps),
                )
            )

    def log_density_snapshot(
        self,
        data_source: str,
        lanes: Mapping[str, Mapping[str, Any]],
        current_waits: Mapping[str, float],
        avg_waits: Mapping[str, float],
    ) -> None:
        now = datetime.now(timezone.utc)
        with self.session_scope() as session:
            for direction, info in lanes.items():
                session.add(
                    TrafficDensity(
                        timestamp=now,
                        data_source=data_source,
                        direction=direction,
                        vehicle_count=int(info.get("vehicle_count", 0)),
                        density_percent=float(info.get("density_percent", 0.0)),
                        level=str(info.get("level", "LOW")),
                        waiting_time_seconds=float(current_waits.get(direction, 0.0)),
                        avg_wait_seconds=float(avg_waits.get(direction, 0.0)),
                    )
                )

    def log_signal_transition(self, entry: Mapping[str, Any]) -> None:
        with self.session_scope() as session:
            session.add(
                SignalHistory(
                    from_direction=entry.get("from_direction"),
                    to_direction=entry.get("to_direction"),
                    from_phase=str(entry.get("from_phase", "INIT")),
                    to_phase=str(entry.get("to_phase", "GREEN")),
                    duration_seconds=float(entry.get("duration_seconds", 0.0)),
                    mode=str(entry.get("mode", "ADAPTIVE")),
                    reason=str(entry.get("reason", "")),
                    wait_time_at_switch=float(entry.get("wait_time_at_switch", 0.0)),
                    signal_states_json=json.dumps(entry.get("signal_states", {})),
                )
            )

    def _parse_date_bounds(
        self, start_date: Optional[str], end_date: Optional[str]
    ) -> tuple[Optional[datetime], Optional[datetime]]:
        start_dt: Optional[datetime] = None
        end_dt: Optional[datetime] = None
        if start_date:
            try:
                parsed = datetime.fromisoformat(start_date.replace("Z", "+00:00"))
                if parsed.tzinfo is None:
                    parsed = parsed.replace(tzinfo=timezone.utc)
                start_dt = parsed
            except ValueError:
                pass
        if end_date:
            try:
                parsed = datetime.fromisoformat(end_date.replace("Z", "+00:00"))
                if parsed.tzinfo is None:
                    parsed = parsed.replace(tzinfo=timezone.utc)
                # Include entire day if date-only string was provided
                if len(end_date.strip()) == 10:
                    parsed = parsed + timedelta(days=1) - timedelta(seconds=1)
                end_dt = parsed
            except ValueError:
                pass
        return start_dt, end_dt

    def query_detections(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        limit: int = 300,
    ) -> list[dict[str, Any]]:
        start_dt, end_dt = self._parse_date_bounds(start_date, end_date)
        with self.session_scope() as session:
            q = session.query(VehicleDetection)
            if start_dt:
                q = q.filter(VehicleDetection.timestamp >= start_dt)
            if end_dt:
                q = q.filter(VehicleDetection.timestamp <= end_dt)
            rows = q.order_by(VehicleDetection.timestamp.desc()).limit(limit).all()
            return [r.to_dict() for r in reversed(rows)]

    def query_density(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        limit: int = 400,
    ) -> list[dict[str, Any]]:
        start_dt, end_dt = self._parse_date_bounds(start_date, end_date)
        with self.session_scope() as session:
            q = session.query(TrafficDensity)
            if start_dt:
                q = q.filter(TrafficDensity.timestamp >= start_dt)
            if end_dt:
                q = q.filter(TrafficDensity.timestamp <= end_dt)
            rows = q.order_by(TrafficDensity.timestamp.desc()).limit(limit).all()
            return [r.to_dict() for r in reversed(rows)]

    def query_signal_history(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        limit: int = 200,
    ) -> list[dict[str, Any]]:
        start_dt, end_dt = self._parse_date_bounds(start_date, end_date)
        with self.session_scope() as session:
            q = session.query(SignalHistory)
            if start_dt:
                q = q.filter(SignalHistory.timestamp >= start_dt)
            if end_dt:
                q = q.filter(SignalHistory.timestamp <= end_dt)
            rows = q.order_by(SignalHistory.timestamp.desc()).limit(limit).all()
            return [r.to_dict() for r in rows]

    def dispose(self) -> None:
        self.Session.remove()
        self.engine.dispose()
