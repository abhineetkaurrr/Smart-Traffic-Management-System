/* Shared real-time dashboard state manager (SocketIO + REST fallback) */

(function () {
    const DIRECTIONS = ["NORTH", "EAST", "SOUTH", "WEST"];
    let overviewCategoryChart = null;
    let lastState = null;

    function setText(id, text) {
        const el = document.getElementById(id);
        if (el) el.textContent = text;
    }

    function setLevelBadge(id, level) {
        const el = document.getElementById(id);
        if (!el) return;
        el.textContent = level;
        el.className = `badge level-${level}`;
    }

    function setProgressBar(id, pct, level) {
        const el = document.getElementById(id);
        if (!el) return;
        el.style.width = `${Math.max(0, Math.min(100, pct))}%`;
        el.className = `progress-fill ${level}`;
    }

    function toast(message, type = "info") {
        const container = document.getElementById("toastContainer");
        if (!container) return;
        const div = document.createElement("div");
        div.className = `toast ${type}`;
        div.textContent = message;
        container.appendChild(div);
        setTimeout(() => {
            div.remove();
        }, 4200);
    }

    function updateHeaderBadges(state) {
        const dsBadge = document.getElementById("dataSourceBadge");
        const dsText = document.getElementById("dataSourceText");
        if (dsBadge && dsText) {
            if (state.data_source === "yolov8") {
                dsBadge.className = "badge badge-green";
                dsText.textContent = "YOLOv8 LIVE";
            } else {
                dsBadge.className = "badge badge-amber";
                dsText.textContent = "SIMULATION";
            }
        }

        const stBadge = document.getElementById("systemStatusBadge");
        const stText = document.getElementById("systemStatusText");
        if (stBadge && stText) {
            const st = state.system_status || "STANDBY";
            stText.textContent = st.replace("_", " ");
            if (st === "ACTIVE") stBadge.className = "badge badge-green";
            else if (st === "SAFE_STOP") stBadge.className = "badge badge-red";
            else stBadge.className = "badge badge-muted";
        }
    }

    function updateOverview(state) {
        const cats = state.category_counts || {};
        setText("kpiTotalVehicles", state.total_vehicles ?? 0);
        setText("kpiTracked", state.currently_tracked ?? 0);
        setText("kpiCars", cats.car ?? 0);
        setText("kpiMotorcycles", cats.motorcycle ?? 0);
        setText("kpiBuses", cats.bus ?? 0);
        setText("kpiTrucks", cats.truck ?? 0);

        const density = state.density || {};
        const lanes = density.lanes || {};
        setText("overallDensityPct", `${density.overall_density_percent ?? 0}%`);
        setText("overallDensityLevel", density.overall_level || "LOW");
        setLevelBadge("overallDensityBadge", density.overall_level || "LOW");

        DIRECTIONS.forEach((d) => {
            const info = lanes[d] || { vehicle_count: 0, density_percent: 0, level: "LOW" };
            setText(`laneCount-${d}`, info.vehicle_count);
            setText(`lanePct-${d}`, `${info.density_percent}%`);
            setLevelBadge(`laneBadge-${d}`, info.level);
            setProgressBar(`laneBar-${d}`, info.density_percent, info.level);
            setLevelBadge(`podLevel-${d}`, info.level);
        });

        const sig = state.signals || {};
        setText("teleActiveDir", sig.active_direction || "NONE");
        setText("teleRemaining", `${(sig.remaining_seconds ?? 0).toFixed(1)}s`);
        setText("teleFrames", state.processed_frames ?? 0);
        setText("teleFps", `${(state.fps ?? 0).toFixed(1)} FPS`);
        setText("teleDevice", (state.detector && state.detector.device) || "cpu");
        setText("signalModeBadge", (sig.mode || "ADAPTIVE").replace("_", " "));

        // Mini category doughnut chart on Overview
        const chartCanvas = document.getElementById("overviewCategoryChart");
        if (chartCanvas && window.Chart) {
            const values = [cats.car ?? 0, cats.motorcycle ?? 0, cats.bus ?? 0, cats.truck ?? 0];
            if (!overviewCategoryChart) {
                overviewCategoryChart = new Chart(chartCanvas, {
                    type: "doughnut",
                    data: {
                        labels: ["Cars", "Motorcycles", "Buses", "Trucks"],
                        datasets: [{
                            data: values,
                            backgroundColor: ["#3b82f6", "#f59e0b", "#22c55e", "#ef4444"],
                            borderColor: "#142038",
                            borderWidth: 2,
                        }],
                    },
                    options: {
                        responsive: true,
                        maintainAspectRatio: false,
                        cutout: "62%",
                        plugins: {
                            legend: { position: "right", labels: { color: "#9bb0cd", boxWidth: 12 } },
                        },
                    },
                });
            } else {
                overviewCategoryChart.data.datasets[0].data = values;
                overviewCategoryChart.update("none");
            }
        }
    }

    function updateDetectionPage(state) {
        const det = state.detector || {};
        setText("detModelName", det.model_name || "yolov8n.pt");
        setText("detModelStatus", det.is_loaded ? "Loaded" : (det.error ? "Unavailable" : "Lazy (loads on run)"));
        setText("detDevice", det.device || "cpu");
        setText("detConfThresh", det.confidence_threshold ?? 0.35);
        setText("detTrackedCount", state.currently_tracked ?? 0);
        setText("detTotalUnique", state.total_vehicles ?? 0);

        const activeCats = state.active_category_counts || {};
        const totCats = state.category_counts || {};
        setText("detActCar", activeCats.car ?? 0);
        setText("detTotCar", totCats.car ?? 0);
        setText("detActMoto", activeCats.motorcycle ?? 0);
        setText("detTotMoto", totCats.motorcycle ?? 0);
        setText("detActBus", activeCats.bus ?? 0);
        setText("detTotBus", totCats.bus ?? 0);
        setText("detActTruck", activeCats.truck ?? 0);
        setText("detTotTruck", totCats.truck ?? 0);

        const tbody = document.getElementById("detectionsTableBody");
        if (tbody) {
            const list = state.detections || [];
            if (!list.length) {
                tbody.innerHTML = `<tr><td colspan="5" style="color:var(--text-muted);text-align:center;">No active detections in current frame.</td></tr>`;
            } else {
                tbody.innerHTML = list.map((item) => `
                    <tr>
                        <td class="mono">#${item.track_id ?? "-"}</td>
                        <td style="text-transform:capitalize;">${item.class_name}</td>
                        <td class="mono">${((item.confidence ?? 0) * 100).toFixed(1)}%</td>
                        <td><span class="badge badge-blue">${item.direction || "CROSSING"}</span></td>
                        <td class="mono" style="color:var(--text-secondary);">[${(item.bbox || []).map((n) => Math.round(n)).join(", ")}]</td>
                    </tr>
                `).join("");
            }
        }
    }

    function updateDensityPage(state) {
        const density = state.density || {};
        const lanes = density.lanes || {};
        const scores = (state.signals && state.signals.priority_scores) || {};
        const waits = (state.signals && state.signals.waiting && state.signals.waiting.current_wait_seconds) || {};

        setText("denOverallPct", `${density.overall_density_percent ?? 0}%`);
        setLevelBadge("denOverallBadge", density.overall_level || "LOW");
        setProgressBar("denOverallBar", density.overall_density_percent ?? 0, density.overall_level || "LOW");

        const th = density.thresholds;
        const legend = document.getElementById("denThresholdLegend");
        if (th && legend) {
            legend.innerHTML = `
                <span>LOW: &lt; ${th.low}%</span>
                <span>MEDIUM: ${th.low}% – ${th.medium}%</span>
                <span>HIGH: ${th.medium}% – ${th.high}%</span>
                <span>CRITICAL: &ge; ${th.high}%</span>
            `;
        }

        DIRECTIONS.forEach((d) => {
            const info = lanes[d] || { vehicle_count: 0, capacity: 15, density_percent: 0, level: "LOW" };
            setLevelBadge(`denBadge-${d}`, info.level);
            setText(`denPct-${d}`, `${info.density_percent}%`);
            setProgressBar(`denBar-${d}`, info.density_percent, info.level);
            setText(`denCount-${d}`, info.vehicle_count);
            setText(`denCap-${d}`, info.capacity);
            setText(`denWait-${d}`, `${(waits[d] ?? 0).toFixed(1)}s`);
            setText(`denScore-${d}`, `${(scores[d] ?? 0).toFixed(2)}`);
        });

        const lanesCfg = state.lanes || {};
        setText("denPresetName", lanesCfg.preset || "four_way_intersection");
        const polyBody = document.getElementById("roiPolygonTableBody");
        if (polyBody && lanesCfg.polygons) {
            polyBody.innerHTML = DIRECTIONS.map((d) => {
                const pts = (lanesCfg.polygons[d] || []).map((p) => `(${p[0]}, ${p[1]})`).join(" ");
                return `<tr><td><strong>${d}</strong></td><td class="mono" style="font-size:11.5px;color:var(--text-secondary);">${pts}</td></tr>`;
            }).join("");
        }

        if (window.ChartsUI && window.ChartsUI.updateDensityLive) {
            window.ChartsUI.updateDensityLive(lanes);
        }
    }

    function applyState(state) {
        if (!state) return;
        lastState = state;
        updateHeaderBadges(state);
        updateOverview(state);
        updateDetectionPage(state);
        updateDensityPage(state);
        if (window.SignalUI && window.SignalUI.update) {
            window.SignalUI.update(state);
        }
        if (window.MonitoringUI && window.MonitoringUI.update) {
            window.MonitoringUI.update(state);
        }
    }

    async function fetchOverview() {
        try {
            const res = await fetch("/api/overview");
            if (!res.ok) return;
            const data = await res.json();
            applyState(data);
        } catch (_err) {
            // Silent retry on next tick
        }
    }

    async function startDemo() {
        try {
            const res = await fetch("/api/monitoring/start_demo", { method: "POST" });
            const data = await res.json();
            if (res.ok && data.ok) {
                applyState(data.state);
                toast("Demo simulation started (synthetic traffic).", "success");
            } else {
                toast(data.error || "Failed to start demo mode.", "error");
            }
        } catch (_err) {
            toast("Network error starting demo mode.", "error");
        }
    }

    async function safeStop() {
        try {
            const res = await fetch("/api/signals/safe_stop", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ reason: "Operator safe-stop button" }),
            });
            const data = await res.json();
            if (res.ok && data.ok) {
                toast("SAFE STOP active: all simulated signals set to RED.", "error");
                fetchOverview();
            }
        } catch (_err) {
            toast("Failed to trigger safe stop.", "error");
        }
    }

    async function resumeAdaptive() {
        try {
            const res = await fetch("/api/signals/resume", { method: "POST" });
            const data = await res.json();
            if (res.ok && data.ok) {
                toast("Resuming adaptive signal scheduling via all-red clearance.", "success");
                fetchOverview();
            }
        } catch (_err) {
            toast("Failed to resume adaptive mode.", "error");
        }
    }

    document.addEventListener("DOMContentLoaded", () => {
        const toggle = document.getElementById("menuToggle");
        const sidebar = document.getElementById("sidebar");
        if (toggle && sidebar) {
            toggle.addEventListener("click", () => sidebar.classList.toggle("open"));
        }

        fetchOverview();

        let socketConnected = false;
        if (window.io) {
            const socket = io({ transports: ["websocket", "polling"] });
            socket.on("connect", () => {
                socketConnected = true;
                setText("socketStatusText", "LIVE");
                const badge = document.getElementById("socketBadge");
                if (badge) badge.className = "badge badge-blue";
            });
            socket.on("disconnect", () => {
                socketConnected = false;
                setText("socketStatusText", "POLL");
                const badge = document.getElementById("socketBadge");
                if (badge) badge.className = "badge badge-muted";
            });
            socket.on("traffic_update", (payload) => applyState(payload));
        }

        // Fallback polling if WebSocket isn't active
        setInterval(() => {
            if (!socketConnected) fetchOverview();
        }, 1200);
    });

    window.TrafficApp = {
        applyState,
        fetchOverview,
        startDemo,
        safeStop,
        resumeAdaptive,
        toast,
        getLastState: () => lastState,
    };
})();
