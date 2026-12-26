"""Central configuration for the AI-Powered Smart Traffic Management System."""

from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")


class Config:
    """Base application configuration loaded from environment variables."""

    # Flask
    SECRET_KEY: str = os.environ.get("SECRET_KEY", "smart-traffic-dev-secret-change-me")
    DEBUG: bool = os.environ.get("FLASK_DEBUG", "false").lower() == "true"
    HOST: str = os.environ.get("HOST", "127.0.0.1")
    PORT: int = int(os.environ.get("PORT", "5000"))

    # Directories
    MODELS_DIR: Path = BASE_DIR / "models"
    DATA_DIR: Path = BASE_DIR / "data"
    UPLOAD_FOLDER: Path = DATA_DIR / "uploads"
    PROCESSED_FOLDER: Path = DATA_DIR / "processed"
    EXPORTS_FOLDER: Path = DATA_DIR / "exports"
    SAMPLES_FOLDER: Path = DATA_DIR / "samples"
    DB_PATH: Path = Path(os.environ.get("DATABASE_PATH", str(DATA_DIR / "traffic.db")))

    # Database
    SQLALCHEMY_DATABASE_URI: str = os.environ.get(
        "DATABASE_URL", f"sqlite:///{DB_PATH.as_posix()}"
    )
    SQLALCHEMY_TRACK_MODIFICATIONS: bool = False

    # Uploads
    MAX_CONTENT_LENGTH: int = int(os.environ.get("MAX_UPLOAD_MB", "150")) * 1024 * 1024
    ALLOWED_VIDEO_EXTENSIONS: set[str] = {"mp4", "avi", "mov", "mkv", "webm"}
    ALLOWED_IMAGE_EXTENSIONS: set[str] = {"jpg", "jpeg", "png", "bmp", "webp"}

    # YOLOv8 Model settings
    YOLO_MODEL_NAME: str = os.environ.get("YOLO_MODEL_NAME", "yolov8n.pt")
    YOLO_MODEL_PATH: Path = MODELS_DIR / YOLO_MODEL_NAME
    DEFAULT_CONFIDENCE_THRESHOLD: float = float(
        os.environ.get("CONFIDENCE_THRESHOLD", "0.35")
    )
    DEFAULT_IOU_THRESHOLD: float = float(os.environ.get("IOU_THRESHOLD", "0.45"))
    AUTO_DOWNLOAD_MODEL: bool = (
        os.environ.get("AUTO_DOWNLOAD_MODEL", "true").lower() == "true"
    )
    DEVICE_PREFERENCE: str = os.environ.get("DEVICE_PREFERENCE", "auto")  # auto|cpu|cuda

    # Target COCO vehicle classes
    VEHICLE_CLASSES: dict[int, str] = {
        2: "car",
        3: "motorcycle",
        5: "bus",
        7: "truck",
    }

    # Traffic directions
    DIRECTIONS: tuple[str, ...] = ("NORTH", "EAST", "SOUTH", "WEST")

    # Traffic density defaults
    DEFAULT_LANE_CAPACITY: int = int(os.environ.get("LANE_CAPACITY", "15"))
    DENSITY_LOW_THRESHOLD: float = float(os.environ.get("DENSITY_LOW_THRESHOLD", "25.0"))
    DENSITY_MEDIUM_THRESHOLD: float = float(
        os.environ.get("DENSITY_MEDIUM_THRESHOLD", "50.0")
    )
    DENSITY_HIGH_THRESHOLD: float = float(
        os.environ.get("DENSITY_HIGH_THRESHOLD", "75.0")
    )

    # Adaptive signal control defaults (seconds)
    MIN_GREEN_SECONDS: int = int(os.environ.get("MIN_GREEN_SECONDS", "10"))
    MAX_GREEN_SECONDS: int = int(os.environ.get("MAX_GREEN_SECONDS", "45"))
    YELLOW_SECONDS: int = int(os.environ.get("YELLOW_SECONDS", "3"))
    ALL_RED_SECONDS: int = int(os.environ.get("ALL_RED_SECONDS", "2"))
    MAX_WAIT_SECONDS: int = int(os.environ.get("MAX_WAIT_SECONDS", "90"))

    # Priority weights for fair adaptive scheduling
    WEIGHT_DENSITY: float = float(os.environ.get("WEIGHT_DENSITY", "0.45"))
    WEIGHT_WAITING_COUNT: float = float(os.environ.get("WEIGHT_WAITING_COUNT", "0.25"))
    WEIGHT_WAITING_TIME: float = float(os.environ.get("WEIGHT_WAITING_TIME", "0.30"))

    # Real-time loop intervals (seconds)
    SOCKET_EMIT_INTERVAL: float = float(os.environ.get("SOCKET_EMIT_INTERVAL", "0.5"))
    DB_SNAPSHOT_INTERVAL: float = float(os.environ.get("DB_SNAPSHOT_INTERVAL", "5.0"))
    DEFAULT_CAMERA_INDEX: int = int(os.environ.get("CAMERA_INDEX", "0"))
    DEFAULT_LANE_PRESET: str = os.environ.get(
        "LANE_PRESET", "four_way_intersection"
    )

    @classmethod
    def ensure_directories(cls) -> None:
        """Create required runtime directories if missing."""
        for directory in (
            cls.MODELS_DIR,
            cls.DATA_DIR,
            cls.UPLOAD_FOLDER,
            cls.PROCESSED_FOLDER,
            cls.EXPORTS_FOLDER,
            cls.SAMPLES_FOLDER,
        ):
            directory.mkdir(parents=True, exist_ok=True)


class TestConfig(Config):
    """Configuration tailored for automated pytest execution."""

    TESTING: bool = True
    DEBUG: bool = False
    SQLALCHEMY_DATABASE_URI: str = "sqlite:///:memory:"
    AUTO_DOWNLOAD_MODEL: bool = False
    SOCKET_EMIT_INTERVAL: float = 0.2
    DB_SNAPSHOT_INTERVAL: float = 60.0
