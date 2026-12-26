"""Flask application factory and SocketIO initialization."""

from __future__ import annotations

import logging
from typing import Optional, Type

from flask import Flask, jsonify, render_template, request
from flask_socketio import SocketIO

from config import Config
from database.db_manager import DatabaseManager
from detection.vehicle_detector import VehicleDetector
from routes import analytics_bp, dashboard_bp, monitoring_bp, settings_bp
from services.analytics_service import AnalyticsService
from services.traffic_service import TrafficService

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def create_app(
    config_class: Type[Config] = Config,
    detector: Optional[VehicleDetector] = None,
    start_background_loop: bool = True,
) -> tuple[Flask, SocketIO]:
    """Build and configure the Flask app, SQLite DB, SocketIO, and services."""
    config_class.ensure_directories()

    app = Flask(__name__)
    app.config.from_object(config_class)

    # Use threading mode for maximum stability on Windows & Python 3.13
    socketio = SocketIO(
        app,
        cors_allowed_origins="*",
        async_mode="threading",
        logger=False,
        engineio_logger=False,
    )

    # Initialize SQLite database automatically on startup
    db_manager = DatabaseManager(config_class.SQLALCHEMY_DATABASE_URI)
    db_manager.init_db()

    # Core runtime services
    traffic_service = TrafficService(
        db_manager=db_manager,
        detector=detector,
        socketio=socketio,
        start_background_loop=start_background_loop,
        emit_interval=config_class.SOCKET_EMIT_INTERVAL,
        snapshot_interval=config_class.DB_SNAPSHOT_INTERVAL,
    )
    analytics_service = AnalyticsService(db_manager=db_manager)

    app.config["DB_MANAGER"] = db_manager
    app.config["TRAFFIC_SERVICE"] = traffic_service
    app.config["ANALYTICS_SERVICE"] = analytics_service
    app.config["SOCKETIO"] = socketio

    # Register modular blueprints
    app.register_blueprint(dashboard_bp)
    app.register_blueprint(monitoring_bp)
    app.register_blueprint(analytics_bp)
    app.register_blueprint(settings_bp)

    # SocketIO event handlers
    @socketio.on("connect")
    def handle_connect():
        socketio.emit("traffic_update", traffic_service.get_overview_state())

    @socketio.on("request_update")
    def handle_request_update():
        socketio.emit("traffic_update", traffic_service.get_overview_state())

    # Error handlers (JSON for API routes, styled HTML for browser routes)
    @app.errorhandler(404)
    def not_found(err):
        if request.path.startswith("/api/"):
            return jsonify({"ok": False, "error": "Endpoint not found."}), 404
        return render_template("404.html", active_page=""), 404

    @app.errorhandler(413)
    def payload_too_large(err):
        return (
            jsonify(
                {
                    "ok": False,
                    "error": "Uploaded file exceeds maximum allowed size limit.",
                }
            ),
            413,
        )

    @app.errorhandler(500)
    def server_error(err):
        logger.exception("Unhandled server error: %s", err)
        if request.path.startswith("/api/"):
            return jsonify({"ok": False, "error": "Internal server error."}), 500
        return render_template("500.html", active_page=""), 500

    return app, socketio
