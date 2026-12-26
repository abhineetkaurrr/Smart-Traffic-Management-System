"""Flask blueprints for dashboard, monitoring, analytics, and settings."""

from routes.analytics_routes import analytics_bp
from routes.dashboard_routes import dashboard_bp
from routes.monitoring_routes import monitoring_bp
from routes.settings_routes import settings_bp

__all__ = ["analytics_bp", "dashboard_bp", "monitoring_bp", "settings_bp"]
