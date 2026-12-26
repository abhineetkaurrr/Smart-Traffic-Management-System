"""Tests for Flask routes, DB initialization, image upload, settings, and CSV export."""

from __future__ import annotations

import io
import cv2
import numpy as np


def test_all_dashboard_pages_return_200(client):
    for route in ("/", "/monitoring", "/detection", "/density", "/signals", "/analytics", "/settings"):
        res = client.get(route)
        assert res.status_code == 200, f"Route {route} failed with {res.status_code}"


def test_404_routes_handled_cleanly(client):
    assert client.get("/nonexistent-page").status_code == 404
    api_404 = client.get("/api/nonexistent-endpoint")
    assert api_404.status_code == 404
    assert api_404.get_json()["ok"] is False


def test_api_overview_and_health(client):
    health = client.get("/api/health").get_json()
    assert health["status"] == "ok"
    assert health["simulation_only"] is True

    overview = client.get("/api/overview").get_json()
    assert "total_vehicles" in overview
    assert "density" in overview
    assert "signals" in overview
    assert set(overview["signals"]["signal_states"].keys()) == {"NORTH", "EAST", "SOUTH", "WEST"}


def test_database_settings_persistence_and_validation(client):
    get_res = client.get("/api/settings").get_json()
    assert "settings" in get_res
    assert get_res["settings"]["min_green_seconds"] == 10

    # Invalid relational threshold must return 400
    bad = client.post(
        "/api/settings",
        json={"density_low_threshold": 60, "density_medium_threshold": 50},
    )
    assert bad.status_code == 400

    # Valid update persists
    ok = client.post(
        "/api/settings",
        json={"confidence_threshold": 0.55, "min_green_seconds": 12, "max_green_seconds": 40},
    )
    assert ok.status_code == 200
    data = ok.get_json()
    assert data["settings"]["confidence_threshold"] == 0.55
    assert data["settings"]["min_green_seconds"] == 12

    reset = client.post("/api/settings/reset").get_json()
    assert reset["settings"]["confidence_threshold"] == 0.35


def test_signal_control_endpoints(client):
    ov = client.post("/api/signals/override", json={"direction": "WEST", "duration_seconds": 15})
    assert ov.status_code == 200
    assert ov.get_json()["signals"]["phase"] == "YELLOW"

    bad = client.post("/api/signals/override", json={"direction": "NORTHWEST"})
    assert bad.status_code == 400

    ss = client.post("/api/signals/safe_stop", json={"reason": "pytest"})
    assert ss.status_code == 200
    assert ss.get_json()["signals"]["safe_stop_active"] is True

    rs = client.post("/api/signals/resume")
    assert rs.status_code == 200
    assert rs.get_json()["signals"]["safe_stop_active"] is False


def test_upload_image_with_mocked_yolo_and_csv_export(client):
    # Encode a valid blank BGR image in memory
    img = np.zeros((540, 960, 3), dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok

    res = client.post(
        "/api/monitoring/upload_image",
        data={"file": (io.BytesIO(buf.tobytes()), "test_frame.jpg")},
        content_type="multipart/form-data",
    )
    assert res.status_code == 200
    body = res.get_json()
    assert body["ok"] is True
    assert body["result"]["data_source"] == "yolov8"
    assert body["result"]["total_vehicles"] == 4

    # Invalid extension rejected
    bad = client.post(
        "/api/monitoring/upload_image",
        data={"file": (io.BytesIO(b"nope"), "bad.txt")},
        content_type="multipart/form-data",
    )
    assert bad.status_code == 400

    # CSV exports return valid text/csv with header rows
    for dataset in ("detections", "density", "signals"):
        exp = client.get(f"/api/analytics/export_csv?dataset={dataset}")
        assert exp.status_code == 200
        assert "text/csv" in exp.content_type
        assert len(exp.get_data(as_text=True).strip().splitlines()) >= 1
