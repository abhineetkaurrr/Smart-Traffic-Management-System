"""Analytics dashboard, summary JSON, and CSV export routes."""

from __future__ import annotations

from flask import Blueprint, Response, current_app, jsonify, render_template, request

analytics_bp = Blueprint("analytics", __name__)


def _analytics():
    return current_app.config["ANALYTICS_SERVICE"]


def _service():
    return current_app.config["TRAFFIC_SERVICE"]


@analytics_bp.route("/analytics")
def analytics_page():
    return render_template("analytics.html", active_page="analytics")


@analytics_bp.route("/api/analytics/summary")
def analytics_summary():
    start_date = request.args.get("start_date")
    end_date = request.args.get("end_date")
    summary = _analytics().get_summary(
        start_date=start_date,
        end_date=end_date,
        live_state=_service().get_overview_state(),
    )
    return jsonify(summary)


@analytics_bp.route("/api/analytics/timeseries")
def analytics_timeseries():
    start_date = request.args.get("start_date")
    end_date = request.args.get("end_date")
    summary = _analytics().get_summary(
        start_date=start_date,
        end_date=end_date,
        live_state=_service().get_overview_state(),
    )
    return jsonify(summary["timeseries"])


@analytics_bp.route("/api/analytics/export_csv")
def export_csv():
    dataset = request.args.get("dataset", "detections")
    start_date = request.args.get("start_date")
    end_date = request.args.get("end_date")
    filename, csv_text = _analytics().export_csv(
        dataset=dataset, start_date=start_date, end_date=end_date
    )
    return Response(
        csv_text,
        mimetype="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )
