/* Chart.js visualizations for Density and Analytics pages */

(function () {
    const chartRefs = {};
    const GRID_COLOR = "rgba(148, 163, 184, 0.12)";
    const TICK_COLOR = "#8fa3c0";

    function baseOptions(yTitle) {
        return {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: { labels: { color: "#cbd5e1", boxWidth: 12 } },
            },
            scales: {
                x: { ticks: { color: TICK_COLOR }, grid: { color: GRID_COLOR } },
                y: {
                    beginAtZero: true,
                    ticks: { color: TICK_COLOR },
                    grid: { color: GRID_COLOR },
                    title: yTitle ? { display: true, text: yTitle, color: TICK_COLOR } : undefined,
                },
            },
        };
    }

    function updateDensityLive(lanes) {
        const canvas = document.getElementById("densityBarChart");
        if (!canvas || !window.Chart) return;
        const dirs = ["NORTH", "EAST", "SOUTH", "WEST"];
        const vals = dirs.map((d) => (lanes[d] ? lanes[d].density_percent : 0));
        const colors = dirs.map((d) => {
            const lvl = lanes[d] ? lanes[d].level : "LOW";
            if (lvl === "CRITICAL") return "#ef4444";
            if (lvl === "HIGH") return "#f97316";
            if (lvl === "MEDIUM") return "#f59e0b";
            return "#22c55e";
        });

        if (!chartRefs.densityBar) {
            chartRefs.densityBar = new Chart(canvas, {
                type: "bar",
                data: {
                    labels: dirs,
                    datasets: [{
                        label: "Density (%)",
                        data: vals,
                        backgroundColor: colors,
                        borderRadius: 6,
                    }],
                },
                options: {
                    ...baseOptions("Density %"),
                    scales: {
                        x: { ticks: { color: TICK_COLOR }, grid: { color: GRID_COLOR } },
                        y: { beginAtZero: true, max: 100, ticks: { color: TICK_COLOR }, grid: { color: GRID_COLOR } },
                    },
                },
            });
        } else {
            chartRefs.densityBar.data.datasets[0].data = vals;
            chartRefs.densityBar.data.datasets[0].backgroundColor = colors;
            chartRefs.densityBar.update("none");
        }
    }

    function setOrUpdateChart(key, canvasId, config) {
        const canvas = document.getElementById(canvasId);
        if (!canvas || !window.Chart) return;
        if (chartRefs[key]) {
            chartRefs[key].destroy();
        }
        chartRefs[key] = new Chart(canvas, config);
    }

    function updateExportLinks(startDate, endDate) {
        const params = new URLSearchParams();
        if (startDate) params.set("start_date", startDate);
        if (endDate) params.set("end_date", endDate);
        const qs = params.toString() ? `&${params.toString()}` : "";

        const det = document.getElementById("btnExportDetections");
        const den = document.getElementById("btnExportDensity");
        const sig = document.getElementById("btnExportSignals");
        if (det) det.href = `/api/analytics/export_csv?dataset=detections${qs}`;
        if (den) den.href = `/api/analytics/export_csv?dataset=density${qs}`;
        if (sig) sig.href = `/api/analytics/export_csv?dataset=signals${qs}`;
    }

    async function loadAnalytics(startDate, endDate) {
        const params = new URLSearchParams();
        if (startDate) params.set("start_date", startDate);
        if (endDate) params.set("end_date", endDate);
        updateExportLinks(startDate, endDate);

        try {
            const res = await fetch(`/api/analytics/summary?${params.toString()}`);
            if (!res.ok) return;
            const data = await res.json();

            const setText = (id, v) => {
                const el = document.getElementById(id);
                if (el) el.textContent = v;
            };
            setText("anRecordCount", data.record_count ?? 0);
            setText("anPeakVehicles", data.peak_vehicles ?? 0);
            setText("anAvgFps", (data.avg_fps ?? 0).toFixed(1));
            setText("anSignalSwitches", data.total_signal_switches ?? 0);

            const ts = data.timeseries || { labels: [], total_vehicles: [], north: [], east: [], south: [], west: [] };
            setOrUpdateChart("volume", "chartVolumeTime", {
                type: "line",
                data: {
                    labels: ts.labels.length ? ts.labels : ["No data"],
                    datasets: [
                        { label: "Total", data: ts.total_vehicles.length ? ts.total_vehicles : [0], borderColor: "#3b82f6", backgroundColor: "rgba(59,130,246,0.12)", tension: 0.3, fill: true },
                        { label: "North", data: ts.north.length ? ts.north : [0], borderColor: "#22c55e", tension: 0.3 },
                        { label: "East", data: ts.east.length ? ts.east : [0], borderColor: "#f59e0b", tension: 0.3 },
                        { label: "South", data: ts.south.length ? ts.south : [0], borderColor: "#0ea5e9", tension: 0.3 },
                        { label: "West", data: ts.west.length ? ts.west : [0], borderColor: "#ef4444", tension: 0.3 },
                    ],
                },
                options: baseOptions("Vehicles"),
            });

            const cats = data.category_distribution || {};
            setOrUpdateChart("cats", "chartCategoryDist", {
                type: "doughnut",
                data: {
                    labels: ["Cars", "Motorcycles", "Buses", "Trucks"],
                    datasets: [{
                        data: [cats.car ?? 0, cats.motorcycle ?? 0, cats.bus ?? 0, cats.truck ?? 0],
                        backgroundColor: ["#3b82f6", "#f59e0b", "#22c55e", "#ef4444"],
                        borderColor: "#142038",
                        borderWidth: 2,
                    }],
                },
                options: {
                    responsive: true,
                    maintainAspectRatio: false,
                    cutout: "58%",
                    plugins: { legend: { position: "bottom", labels: { color: "#cbd5e1" } } },
                },
            });

            const dirs = ["NORTH", "EAST", "SOUTH", "WEST"];
            const denDir = data.avg_density_by_direction || {};
            setOrUpdateChart("denDir", "chartDensityDir", {
                type: "bar",
                data: {
                    labels: dirs,
                    datasets: [{
                        label: "Avg Density (%)",
                        data: dirs.map((d) => denDir[d] ?? 0),
                        backgroundColor: ["#3b82f6", "#0ea5e9", "#22c55e", "#f59e0b"],
                        borderRadius: 6,
                    }],
                },
                options: baseOptions("%"),
            });

            const waitDir = data.avg_wait_by_direction || {};
            setOrUpdateChart("waitDir", "chartWaitDir", {
                type: "bar",
                data: {
                    labels: dirs,
                    datasets: [{
                        label: "Avg Wait (s)",
                        data: dirs.map((d) => waitDir[d] ?? 0),
                        backgroundColor: "#f59e0b",
                        borderRadius: 6,
                    }],
                },
                options: baseOptions("Seconds"),
            });

            const greenAlloc = data.green_allocation_seconds || {};
            setOrUpdateChart("greenAlloc", "chartGreenAlloc", {
                type: "bar",
                data: {
                    labels: dirs,
                    datasets: [{
                        label: "Green Allocated (s)",
                        data: dirs.map((d) => greenAlloc[d] ?? 0),
                        backgroundColor: "#22c55e",
                        borderRadius: 6,
                    }],
                },
                options: baseOptions("Seconds"),
            });

            const tbody = document.getElementById("analyticsSignalHistoryBody");
            if (tbody) {
                const hist = data.signal_history || [];
                if (!hist.length) {
                    tbody.innerHTML = `<tr><td colspan="8" style="text-align:center;color:var(--text-muted);">No signal history records in this range.</td></tr>`;
                } else {
                    tbody.innerHTML = hist.map((h) => `
                        <tr>
                            <td class="mono">${(h.timestamp || "").replace("T", " ").slice(0, 19)}</td>
                            <td>${h.from_direction || "-"}</td>
                            <td><strong>${h.to_direction || "ALL"}</strong></td>
                            <td><span class="badge badge-blue">${h.from_phase} &rarr; ${h.to_phase}</span></td>
                            <td class="mono">${h.duration_seconds}s</td>
                            <td>${h.mode}</td>
                            <td class="mono">${(h.wait_time_at_switch ?? 0).toFixed(1)}s</td>
                            <td style="font-size:11.5px;color:var(--text-secondary);">${h.reason || ""}</td>
                        </tr>
                    `).join("");
                }
            }
        } catch (err) {
            console.error("Analytics fetch error", err);
        }
    }

    document.addEventListener("DOMContentLoaded", () => {
        if (document.getElementById("chartVolumeTime")) {
            loadAnalytics();
            const btnApply = document.getElementById("btnApplyAnalyticsFilter");
            const btnReset = document.getElementById("btnResetAnalyticsFilter");
            if (btnApply) {
                btnApply.addEventListener("click", () => {
                    const s = document.getElementById("filterStartDate").value;
                    const e = document.getElementById("filterEndDate").value;
                    loadAnalytics(s, e);
                });
            }
            if (btnReset) {
                btnReset.addEventListener("click", () => {
                    document.getElementById("filterStartDate").value = "";
                    document.getElementById("filterEndDate").value = "";
                    loadAnalytics();
                });
            }
        }
    });

    window.ChartsUI = { updateDensityLive, loadAnalytics };
})();
