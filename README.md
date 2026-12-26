# AI-Powered Smart Traffic Management System (YOLOv8)

An intelligent, modular four-way intersection traffic management and simulation platform built with **YOLOv8**, **OpenCV**, **Python**, **Flask**, **Flask-SocketIO**, **SQLAlchemy (SQLite)**, and **Chart.js**.

> **Safety Notice:** All traffic signal control operates strictly in **simulation mode**. This application does **not** connect to physical traffic controllers or live road infrastructure.

---

## Problem Statement

Fixed-timer traffic signals cannot adapt to fluctuating lane congestion. Busy approaches experience unnecessary queues while lightly loaded approaches hold green phases for empty lanes—or, in naive density-only controllers, low-density lanes suffer starvation indefinitely.

## Project Objectives

1. Detect and classify vehicles (**cars, motorcycles, buses, trucks**) in traffic videos, images, and webcam feeds using **YOLOv8n**.
2. Track vehicles across frames with persistent IDs to prevent duplicate counting.
3. Estimate lane-wise traffic density (**LOW, MEDIUM, HIGH, CRITICAL**) across four configurable intersection approaches (**North, East, South, West**).
4. Adjust simulated traffic signal timings adaptively using **density, waiting vehicle count, and waiting time** to maximize flow while preventing starvation.
5. Enforce strict safety transitions (**mandatory yellow**, **all-red clearance**, **conflict prevention**, **manual override**, and **safe-stop**).
6. Provide a responsive real-time Flask dashboard with SQLite persistence, interactive Chart.js analytics, date filtering, and CSV export.

---

## Key Features

- **YOLOv8n Vehicle Detection**: Pretrained model with lazy loading, configurable confidence/IoU thresholds, auto CUDA detection with CPU fallback, and automatic weights download to `models/yolov8n.pt`.
- **Multi-Object Tracking**: Ultralytics ByteTrack integration with a built-in deterministic IoU + centroid fallback tracker for duplicate-free category and lane counting.
- **Configurable Lane ROIs**: Normalized polygon presets (`four_way_intersection`, `split_quadrants`, `top_down`, `single_road_vertical`) using ray-casting point-in-polygon assignment.
- **Density Estimation**: Continuous percentage and 4-level congestion classification (`LOW`, `MEDIUM`, `HIGH`, `CRITICAL`) per direction and overall.
- **Fair Adaptive Signal Control**: Composite priority score combining density, waiting queue size, and continuous waiting time with bounded anti-starvation guarantee (`max_wait_seconds`).
- **Safety State Machine**: Guarantees mutual exclusion (no conflicting greens), mandatory `YELLOW` and `ALL_RED` intervals, safe manual override, and instant `SAFE_STOP`.
- **Interactive Dark-Navy Dashboard**: Seven dedicated views (*Overview, Live Traffic Monitoring, Vehicle Detection, Traffic Density, Signal Management, Analytics & Reports, Settings*) powered by Flask-SocketIO real-time updates.
- **Clear Provenance**: Clearly separates real **YOLOv8 predictions** (`data_source: "yolov8"`) from **Demo Simulation** synthetic traffic (`data_source: "simulation"`).
- **Analytics & Export**: SQLite + SQLAlchemy persistence (`VehicleDetection`, `TrafficDensity`, `SignalHistory`, `SystemSettings`), Chart.js visualizations, date-range filters, and CSV downloads.

---

## Technology Stack

| Category | Technologies |
| --- | --- |
| Backend | Python, Flask, Flask-SocketIO, python-dotenv |
| Computer Vision & AI | YOLOv8n (`ultralytics`), PyTorch, OpenCV, Pillow |
| Data & Analytics | NumPy, Pandas, Chart.js |
| Database | SQLite, SQLAlchemy |
| Frontend | HTML5, CSS3, JavaScript (ES6+) |
| Testing | pytest, pytest-cov |

---

## System Architecture

```text
Traffic Video / Image / Webcam / Demo Simulator
                     |
                     v
          OpenCV Frame Processing
                     |
                     v
          YOLOv8n Vehicle Detection
                     |
                     v
      Vehicle Tracking (ByteTrack / IoU)
                     |
                     v
         Lane-wise Vehicle Counting
                     |
                     v
         Traffic Density Estimation
                     |
                     v
          Waiting-Time Calculation
                     |
                     v
     Adaptive Traffic Signal Controller
                     |
                     v
    4-Way Intersection Simulation (Safety FSM)
                     |
        +------------+------------+
        v                         v
  Flask Dashboard            SQLite Database
  (SocketIO + Chart.js)      (Reports + CSV)
```

For full architectural details, see [docs/system_architecture.md](docs/system_architecture.md).

---

## Project Folder Structure

```text
Smart-Traffic-Control-System/
├── app.py
├── run.py
├── config.py
├── requirements.txt
├── .env.example
├── .gitignore
├── LICENSE
├── README.md
├── models/
│   └── .gitkeep                 # yolov8n.pt stored here (gitignored)
├── detection/
│   ├── __init__.py
│   ├── vehicle_detector.py      # YOLOv8n wrapper, CUDA/CPU auto-detect, overlays
│   ├── vehicle_tracker.py       # Persistent IDs, ByteTrack sync + IoU fallback
│   └── video_processor.py       # Background video/webcam/demo/image processor
├── traffic/
│   ├── __init__.py
│   ├── lane_manager.py          # Configurable ROI polygons & presets
│   ├── density_estimator.py     # Density % and LOW/MEDIUM/HIGH/CRITICAL levels
│   ├── waiting_time_manager.py  # Wait timers & anti-starvation overdue tracking
│   ├── safety_manager.py        # Mutual exclusion & transition validation
│   ├── signal_controller.py     # Fair adaptive 4-way signal FSM
│   └── simulator.py             # Synthetic Demo Mode intersection renderer
├── database/
│   ├── __init__.py
│   ├── models.py                # VehicleDetection, TrafficDensity, SignalHistory, SystemSettings
│   └── db_manager.py            # SQLite engine, schema init, CRUD, queries
├── services/
│   ├── __init__.py
│   ├── traffic_service.py       # Real-time orchestration + SocketIO emitter
│   └── analytics_service.py     # Pandas aggregations & CSV exports
├── routes/
│   ├── __init__.py
│   ├── dashboard_routes.py
│   ├── monitoring_routes.py
│   ├── analytics_routes.py
│   └── settings_routes.py
├── templates/
│   ├── base.html
│   ├── dashboard.html
│   ├── monitoring.html
│   ├── detection.html
│   ├── density.html
│   ├── signals.html
│   ├── analytics.html
│   ├── settings.html
│   ├── 404.html
│   └── 500.html
├── static/
│   ├── css/
│   │   ├── style.css
│   │   ├── dashboard.css
│   │   └── monitoring.css
│   ├── js/
│   │   ├── dashboard.js
│   │   ├── monitoring.js
│   │   ├── traffic_signals.js
│   │   └── charts.js
│   └── images/
│       └── logo.png
├── data/
│   ├── uploads/
│   ├── processed/
│   ├── exports/
│   └── samples/
├── tests/
│   ├── __init__.py
│   ├── conftest.py
│   ├── test_detection.py
│   ├── test_density.py
│   ├── test_waiting_time.py
│   ├── test_signal_controller.py
│   └── test_routes.py
└── docs/
    ├── system_architecture.md
    ├── algorithm_explanation.md
    └── installation_guide.md
```

---

## Installation & Execution (Windows)

Create virtual environment:

```powershell
python -m venv venv
```

Activate on Windows:

```powershell
venv\Scripts\activate
```

Install dependencies:

```powershell
python -m pip install -r requirements.txt
```

Run the application:

```powershell
python run.py
```

Open `http://127.0.0.1:5000` in your browser.

For troubleshooting and optional `.env` configuration, see [docs/installation_guide.md](docs/installation_guide.md).

---

## Demonstration Modes

1. **Demo Simulation Mode**: Click **Demo Mode** in the top bar (or on *Live Traffic Monitoring*). Renders an animated 4-way intersection with moving vehicles obeying live signal states—no webcam or sample video required. Clearly badged as `SIMULATION`.
2. **Uploaded Traffic Video Mode**: Upload `.mp4`, `.avi`, `.mov`, `.mkv`, or `.webm` files on *Live Traffic Monitoring*. Runs real YOLOv8n + tracking in a background thread. Badged as `YOLOv8 LIVE`.
3. **Uploaded Traffic Image Mode**: Upload `.jpg`, `.jpeg`, `.png`, `.bmp`, or `.webp` images on *Live Traffic Monitoring* to get annotated bounding boxes, category counts, and inference latency.
4. **Webcam Monitoring Mode**: Enter your camera index (default `0`) and click **Start Webcam**. Disconnects and stop actions cleanly release OpenCV resources.
5. **Simulated Four-Way Intersection**: Visible on both **Overview** and **Signal Management** with live signal heads, countdown timer, manual override (via safe clearance), and safe-stop control.

---

## Algorithms Summary

- **Traffic Density**: $\text{density\%}(d) = \min(100, \frac{\text{count}(d)}{\text{capacity}} \times 100)$, mapped to `LOW`, `MEDIUM`, `HIGH`, or `CRITICAL`.
- **Waiting-Time Prioritization**: Each red/yellow direction accumulates waiting time. Directions reaching `max_wait_seconds` are marked overdue and prioritized to eliminate starvation.
- **Adaptive Signal Scheduling**: Combines normalized density, waiting vehicle count, and waiting time with configurable weights to choose the next phase and compute dynamic green duration bounded between `min_green_seconds` and `max_green_seconds`.

See [docs/algorithm_explanation.md](docs/algorithm_explanation.md) for equations and state machine rules.

---

## Screenshots

*(Add screenshots of your running deployment inside `docs/screenshots/` and link them here.)*

- `Overview Dashboard` — KPI cards, visual 4-way intersection, lane density bars, upcoming signal phases
- `Live Traffic Monitoring` — MJPEG stream with bounding boxes, video/image dropzones, FPS telemetry
- `Signal Management` — Manual override controls, safety badges, waiting-time monitor, transition audit log
- `Analytics & Reports` — Chart.js time-series, category distribution, density/wait/green bar charts, CSV exports

---

## Running Tests

```powershell
pytest -v
```

---

## Limitations

- Operates strictly in simulation mode (no real-world traffic controller hardware integration).
- CPU inference throughput depends on input video resolution and host hardware; GPU (CUDA) accelerates frame rates significantly.
- Single-camera ROI lane assignment works best when the camera perspective matches the chosen preset in **Settings**.
- No emergency vehicle detection or emergency priority preemption is included.

## Future Enhancements

- Multi-camera RTSP ingestion for synchronized multi-intersection green-wave coordination.
- Editable interactive canvas ROI polygon drawing inside the Settings page.
- Automated PDF executive report generation alongside CSV exports.

## License & Third-Party Notices

Released under the [MIT License](LICENSE). Uses pretrained YOLOv8 weights by Ultralytics (AGPL-3.0 / Enterprise licensing applies to Ultralytics models—review upstream terms before commercial distribution), OpenCV, PyTorch, Flask, SQLAlchemy, and Chart.js.
