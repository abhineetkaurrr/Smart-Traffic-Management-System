"""Dashboard page routes and live overview API endpoint."""

from __future__ import annotations

from flask import Blueprint, current_app, jsonify, render_template

dashboard_bp = Blueprint("dashboard", __name__)


def _service():
    return current_app.config["TRAFFIC_SERVICE"]


@dashboard_bp.route("/")
def overview():
    return render_template("dashboard.html", active_page="overview")


@dashboard_bp.route("/detection")
def detection_page():
    return render_template("detection.html", active_page="detection")


@dashboard_bp.route("/density")
def density_page():
    return render_template("density.html", active_page="density")


@dashboard_bp.route("/signals")
def signals_page():
    return render_template("signals.html", active_page="signals")


@dashboard_bp.route("/api/overview")
def api_overview():
    return jsonify(_service().get_overview_state())


@dashboard_bp.route("/api/health")
def api_health():
    svc = _service()
    return jsonify(
        {
            "status": "ok",
            "detector": svc.detector.get_status(),
            "stream": svc.video_processor.get_status(),
            "simulation_only": True,
        }
    )
