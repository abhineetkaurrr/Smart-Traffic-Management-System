"""Vehicle detection, tracking, and video processing package."""

from detection.vehicle_detector import Detection, VehicleDetector
from detection.vehicle_tracker import TrackedVehicle, VehicleTracker
from detection.video_processor import VideoProcessor

__all__ = [
    "Detection",
    "TrackedVehicle",
    "VehicleDetector",
    "VehicleTracker",
    "VideoProcessor",
]
