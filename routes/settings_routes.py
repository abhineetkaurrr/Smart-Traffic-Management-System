"""Settings page and runtime configuration API routes."""

from __future__ import annotations

import json

from flask import Blueprint, current_app, jsonify, render_template, request

from traffic.lane_manager import LANE_PRESETS

settings_bp = Blueprint("settings", __name__)


def _service():
    return current_app.config["TRAFFIC_SERVICE"]


@settings_bp.route("/settings")
def settings_page():
    return render_template("settings.html", active_page="settings")


@settings_bp.route("/api/settings", methods=["GET"])
def get_settings():
    svc = _service()
    settings = svc.db.get_settings()
    return jsonify(
        {
            "settings": settings,
            "lanes": svc.lane_manager.get_config(),
            "detector": svc.detector.get_status(),
            "available_presets": list(LANE_PRESETS.keys()),
        }
    )


@settings_bp.route("/api/settings", methods=["POST", "PUT"])
def update_settings():
    body = request.get_json(silent=True) or {}
    updates: dict = {}
    try:
        float_fields = {
            "confidence_threshold": (0.05, 0.95),
            "iou_threshold": (0.1, 0.95),
            "density_low_threshold": (1.0, 90.0),
            "density_medium_threshold": (2.0, 95.0),
            "density_high_threshold": (3.0, 100.0),
            "weight_density": (0.0, 2.0),
            "weight_waiting_count": (0.0, 2.0),
            "weight_waiting_time": (0.0, 2.0),
        }
        int_fields = {
            "lane_capacity": (1, 200),
            "min_green_seconds": (3, 120),
            "max_green_seconds": (5, 300),
            "yellow_seconds": (1, 15),
            "all_red_seconds": (1, 15),
            "max_wait_seconds": (10, 600),
        }

        for k, (lo, hi) in float_fields.items():
            if k in body:
                val = float(body[k])
                if not (lo <= val <= hi):
                    return jsonify({"ok": False, "error": f"{k} must be between {lo} and {hi}."}), 400
                updates[k] = val

        for k, (lo, hi) in int_fields.items():
            if k in body:
                val = int(body[k])
                if not (lo <= val <= hi):
                    return jsonify({"ok": False, "error": f"{k} must be between {lo} and {hi}."}), 400
                updates[k] = val

        # Validate relational constraints against merged current settings
        curr = _service().db.get_settings()
        low = updates.get("density_low_threshold", curr["density_low_threshold"])
        med = updates.get("density_medium_threshold", curr["density_medium_threshold"])
        high = updates.get("density_high_threshold", curr["density_high_threshold"])
        if not (0 < low < med < high <= 100):
            return (
                jsonify({"ok": False, "error": "Density thresholds must satisfy 0 < LOW < MEDIUM < HIGH <= 100."}),
                400,
            )

        min_g = updates.get("min_green_seconds", curr["min_green_seconds"])
        max_g = updates.get("max_green_seconds", curr["max_green_seconds"])
        if max_g < min_g:
            return (
                jsonify({"ok": False, "error": "max_green_seconds must be >= min_green_seconds."}),
                400,
            )

        if "device_preference" in body:
            pref = str(body["device_preference"]).lower().strip()
            if pref not in ("auto", "cpu", "cuda"):
                return jsonify({"ok": False, "error": "device_preference must be auto, cpu, or cuda."}), 400
            updates["device_preference"] = pref

        if "auto_download_model" in body:
            updates["auto_download_model"] = bool(body["auto_download_model"])

        if "lane_preset" in body:
            preset = str(body["lane_preset"]).strip()
            if preset in LANE_PRESETS:
                updates["lane_preset"] = preset
                updates["lane_polygons_json"] = None
            elif preset != "custom":
                return jsonify({"ok": False, "error": f"Unknown lane preset: {preset}"}), 400

        if "lane_polygons" in body and body["lane_polygons"]:
            polys = body["lane_polygons"]
            if isinstance(polys, str):
                polys = json.loads(polys)
            _service().lane_manager.set_custom_polygons(polys)
            updates["lane_preset"] = "custom"
            updates["lane_polygons_json"] = json.dumps(polys)

        saved = _service().apply_settings(updates)
        return jsonify(
            {
                "ok": True,
                "settings": saved,
                "lanes": _service().lane_manager.get_config(),
                "detector": _service().detector.get_status(),
            }
        )
    except (TypeError, ValueError, json.JSONDecodeError) as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400


@settings_bp.route("/api/settings/reset", methods=["POST"])
def reset_settings():
    saved = _service().reset_settings()
    return jsonify(
        {
            "ok": True,
            "settings": saved,
            "lanes": _service().lane_manager.get_config(),
        }
    )


@settings_bp.route("/api/settings/lanes", methods=["GET"])
def get_lanes():
    return jsonify(_service().lane_manager.get_config())
