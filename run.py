"""Entry point for running the Smart Traffic Management System locally."""

from __future__ import annotations

import atexit
import logging

from app import create_app
from config import Config

logger = logging.getLogger(__name__)


def main() -> None:
    app, socketio = create_app(Config)
    traffic_service = app.config["TRAFFIC_SERVICE"]
    db_manager = app.config["DB_MANAGER"]

    def _cleanup() -> None:
        logger.info("Shutting down Smart Traffic Management System...")
        traffic_service.shutdown()
        db_manager.dispose()

    atexit.register(_cleanup)

    print("=" * 68)
    print("  AI-Powered Smart Traffic Management System (Simulation Mode)")
    print(f"  Dashboard URL : http://{Config.HOST}:{Config.PORT}")
    print(f"  Model Path    : {Config.YOLO_MODEL_PATH}")
    print(f"  Device Mode   : {Config.DEVICE_PREFERENCE}")
    print("=" * 68)

    socketio.run(
        app,
        host=Config.HOST,
        port=Config.PORT,
        debug=Config.DEBUG,
        use_reloader=False,
        allow_unsafe_werkzeug=True,
    )


if __name__ == "__main__":
    main()
