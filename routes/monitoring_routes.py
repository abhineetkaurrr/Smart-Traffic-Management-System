"""Live monitoring, MJPEG stream, file upload, and signal control routes."""

from __future__ import annotations

import logging
import time
import uuid
from pathlib import Path
from typing import Generator

from flask import (
    Blueprint,
    Response,
    current_app,
    jsonify,
    render_template,
    request,
    send_from_directory,
)
from werkzeug.utils import secure_filename

from config import Config

logger = logging.getLogger(__name__)
monitoring_bp = Blueprint("monitoring", __name__)


def _service():
    return current_app.config["TRAFFIC_SERVICE"]


def _allowed_extension(filename: str, allowed: set[str]) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in allowed


def _mjpeg_generator(svc) -> Generator[bytes, None, None]:
    while True:
        frame_bytes = svc.video_processor.get_latest_frame_jpeg()
        if frame_bytes:
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
            )
        time.sleep(0.065)


@monitoring_bp.route("/monitoring")
def monitoring_page():
    return render_template("monitoring.html", active_page="monitoring")


@monitoring_bp.route("/video_feed")
def video_feed():
    svc = _service()
    return Response(
        _mjpeg_generator(svc),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


@monitoring_bp.route("/api/monitoring/status")
def monitoring_status():
    return jsonify(_service().video_processor.get_status())


@monitoring_bp.route("/api/monitoring/start_demo", methods=["POST"])
def start_demo():
    try:
        state = _service().start_demo()
        return jsonify({"ok": True, "state": state})
    except Exception as exc:
        logger.exception("Failed to start demo simulation")
        return jsonify({"ok": False, "error": str(exc)}), 500


@monitoring_bp.route("/api/monitoring/start_webcam", methods=["POST"])
def start_webcam():
    body = request.get_json(silent=True) or {}
    camera_index = body.get("camera_index", Config.DEFAULT_CAMERA_INDEX)
    try:
        cam_idx = int(camera_index)
    except (TypeError, ValueError):
        return jsonify({"ok": False, "error": "Invalid camera index."}), 400
    try:
        state = _service().start_webcam(cam_idx)
        return jsonify({"ok": True, "state": state})
    except Exception as exc:
        logger.exception("Failed to start webcam stream")
        return jsonify({"ok": False, "error": str(exc)}), 500


@monitoring_bp.route("/api/monitoring/upload_video", methods=["POST"])
def upload_video():
    if "file" not in request.files:
        return jsonify({"ok": False, "error": "No video file provided."}), 400
    file = request.files["file"]
    if not file or not file.filename:
        return jsonify({"ok": False, "error": "Empty filename."}), 400
    if not _allowed_extension(file.filename, Config.ALLOWED_VIDEO_EXTENSIONS):
        allowed = ", ".join(sorted(Config.ALLOWED_VIDEO_EXTENSIONS))
        return (
            jsonify({"ok": False, "error": f"Unsupported video format. Allowed: {allowed}."}),
            400,
        )

    safe_name = f"{uuid.uuid4().hex[:8]}_{secure_filename(file.filename)}"
    upload_dir = Path(current_app.config["UPLOAD_FOLDER"])
    upload_dir.mkdir(parents=True, exist_ok=True)
    save_path = upload_dir / safe_name
    file.save(str(save_path))

    try:
        loop = str(request.form.get("loop", "true")).lower() != "false"
        state = _service().start_video(save_path, loop=loop)
        return jsonify({"ok": True, "filename": safe_name, "state": state})
    except Exception as exc:
        logger.exception("Failed to process uploaded video")
        return jsonify({"ok": False, "error": str(exc)}), 500


@monitoring_bp.route("/api/monitoring/upload_image", methods=["POST"])
def upload_image():
    if "file" not in request.files:
        return jsonify({"ok": False, "error": "No image file provided."}), 400
    file = request.files["file"]
    if not file or not file.filename:
        return jsonify({"ok": False, "error": "Empty filename."}), 400
    if not _allowed_extension(file.filename, Config.ALLOWED_IMAGE_EXTENSIONS):
        allowed = ", ".join(sorted(Config.ALLOWED_IMAGE_EXTENSIONS))
        return (
            jsonify({"ok": False, "error": f"Unsupported image format. Allowed: {allowed}."}),
            400,
        )

    uid = uuid.uuid4().hex[:8]
    safe_name = f"{uid}_{secure_filename(file.filename)}"
    upload_dir = Path(current_app.config["UPLOAD_FOLDER"])
    processed_dir = Path(current_app.config["PROCESSED_FOLDER"])
    upload_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)

    in_path = upload_dir / safe_name
    out_name = f"annotated_{uid}.jpg"
    out_path = processed_dir / out_name
    file.save(str(in_path))

    try:
        result = _service().process_image(in_path, out_path)
        result["annotated_url"] = f"/api/monitoring/processed/{out_name}"
        return jsonify({"ok": True, "result": result})
    except ValueError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    except RuntimeError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 503
    except Exception as exc:
        logger.exception("Failed to process uploaded image")
        return jsonify({"ok": False, "error": str(exc)}), 500


@monitoring_bp.route("/api/monitoring/processed/<path:filename>")
def get_processed_file(filename: str):
    processed_dir = Path(current_app.config["PROCESSED_FOLDER"])
    return send_from_directory(str(processed_dir), secure_filename(filename))


@monitoring_bp.route("/api/monitoring/stop", methods=["POST"])
def stop_stream():
    state = _service().stop_stream()
    return jsonify({"ok": True, "state": state})


@monitoring_bp.route("/api/detection/summary")
def detection_summary():
    state = _service().get_overview_state()
    return jsonify(
        {
            "data_source": state["data_source"],
            "mode": state["mode"],
            "total_vehicles": state["total_vehicles"],
            "currently_tracked": state["currently_tracked"],
            "category_counts": state["category_counts"],
            "active_category_counts": state["active_category_counts"],
            "detections": state["detections"],
            "detector": state["detector"],
            "fps": state["fps"],
            "processed_frames": state["processed_frames"],
        }
    )


@monitoring_bp.route("/api/density/current")
def density_current():
    state = _service().get_overview_state()
    return jsonify(
        {
            "data_source": state["data_source"],
            "density": state["density"],
            "lanes": state["lanes"],
            "waiting": state["signals"]["waiting"],
        }
    )


@monitoring_bp.route("/api/signals/status")
def signals_status():
    return jsonify(_service().signal_controller.get_status())


@monitoring_bp.route("/api/signals/override", methods=["POST"])
def signals_override():
    body = request.get_json(silent=True) or {}
    direction = body.get("direction", "")
    duration = body.get("duration_seconds")
    try:
        dur_val = int(duration) if duration not in (None, "") else None
        status = _service().signal_controller.manual_override(direction, dur_val)
        return jsonify({"ok": True, "signals": status})
    except ValueError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400


@monitoring_bp.route("/api/signals/safe_stop", methods=["POST"])
def signals_safe_stop():
    body = request.get_json(silent=True) or {}
    reason = str(body.get("reason") or "Operator safe-stop activated")
    status = _service().signal_controller.trigger_safe_stop(reason=reason)
    return jsonify({"ok": True, "signals": status})


@monitoring_bp.route("/api/signals/resume", methods=["POST"])
def signals_resume():
    status = _service().signal_controller.resume_adaptive()
    return jsonify({"ok": True, "signals": status})
