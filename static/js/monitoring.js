/* Monitoring page controls: demo, webcam, video upload, and single-image upload */

(function () {
    const DIRECTIONS = ["NORTH", "EAST", "SOUTH", "WEST"];

    function setText(id, val) {
        const el = document.getElementById(id);
        if (el) el.textContent = val;
    }

    function updateMonitoring(state) {
        const stream = state.stream || {};
        setText("monModeBadge", (stream.mode || "idle").toUpperCase());
        setText("monSourceLabel", stream.source_label || "Standby");
        setText("monFps", (state.fps ?? 0).toFixed(1));
        setText("monFrames", state.processed_frames ?? 0);
        setText("monTracked", state.currently_tracked ?? 0);
        setText("monTotal", state.total_vehicles ?? 0);

        const sig = state.signals || {};
        const sigEl = document.getElementById("monStreamSignal");
        if (sigEl) {
            const p = sig.phase || "GREEN";
            sigEl.textContent = p === "ALL_RED" || p === "SAFE_STOP" ? p.replace("_", " ") : `${sig.active_direction || "-"}: ${p}`;
            sigEl.className = `badge ${p === "GREEN" ? "badge-green" : (p === "YELLOW" ? "badge-amber" : "badge-red")}`;
        }

        const errEl = document.getElementById("monErrorBanner");
        if (errEl) {
            if (stream.error) {
                errEl.style.display = "flex";
                errEl.textContent = stream.error;
            } else {
                errEl.style.display = "none";
            }
        }

        const lanes = (state.density && state.density.lanes) || {};
        DIRECTIONS.forEach((d) => {
            const info = lanes[d] || { vehicle_count: 0, density_percent: 0, level: "LOW" };
            setText(`monLaneCount-${d}`, info.vehicle_count);
            setText(`monLanePct-${d}`, `${info.density_percent}%`);
            const badge = document.getElementById(`monLaneBadge-${d}`);
            if (badge) {
                badge.textContent = info.level;
                badge.className = `badge level-${info.level}`;
            }
            const bar = document.getElementById(`monLaneBar-${d}`);
            if (bar) {
                bar.style.width = `${Math.max(0, Math.min(100, info.density_percent))}%`;
                bar.className = `progress-fill ${info.level}`;
            }
        });
    }

    function wireDropzone(zoneId, inputId, onFile) {
        const zone = document.getElementById(zoneId);
        const input = document.getElementById(inputId);
        if (!zone || !input) return;

        zone.addEventListener("click", () => input.click());
        input.addEventListener("change", () => {
            if (input.files && input.files[0]) onFile(input.files[0]);
            input.value = "";
        });
        ["dragenter", "dragover"].forEach((evt) => {
            zone.addEventListener(evt, (e) => {
                e.preventDefault();
                zone.classList.add("dragover");
            });
        });
        ["dragleave", "drop"].forEach((evt) => {
            zone.addEventListener(evt, (e) => {
                e.preventDefault();
                zone.classList.remove("dragover");
            });
        });
        zone.addEventListener("drop", (e) => {
            const files = e.dataTransfer && e.dataTransfer.files;
            if (files && files[0]) onFile(files[0]);
        });
    }

    async function uploadVideo(file) {
        setText("videoUploadStatus", "Uploading...");
        const formData = new FormData();
        formData.append("file", file);
        const loopEl = document.getElementById("videoLoopCheckbox");
        formData.append("loop", loopEl && loopEl.checked ? "true" : "false");

        try {
            const res = await fetch("/api/monitoring/upload_video", {
                method: "POST",
                body: formData,
            });
            const data = await res.json();
            if (res.ok && data.ok) {
                setText("videoUploadStatus", `Playing: ${file.name}`);
                window.TrafficApp.toast("Video uploaded. Starting YOLOv8 processing.", "success");
                if (data.state) window.TrafficApp.applyState(data.state);
            } else {
                setText("videoUploadStatus", "Upload failed");
                window.TrafficApp.toast(data.error || "Video upload failed.", "error");
            }
        } catch (_err) {
            setText("videoUploadStatus", "Network error");
            window.TrafficApp.toast("Network error uploading video.", "error");
        }
    }

    async function uploadImage(file) {
        const formData = new FormData();
        formData.append("file", file);
        window.TrafficApp.toast("Running YOLOv8 image detection...", "info");

        try {
            const res = await fetch("/api/monitoring/upload_image", {
                method: "POST",
                body: formData,
            });
            const data = await res.json();
            if (res.ok && data.ok && data.result) {
                const r = data.result;
                const area = document.getElementById("imageResultArea");
                const img = document.getElementById("imageResultImg");
                const meta = document.getElementById("imageResultMeta");
                const counts = document.getElementById("imageResultCounts");
                if (area) area.style.display = "block";
                if (img) img.src = `${r.annotated_url}?t=${Date.now()}`;
                if (meta) meta.textContent = `${r.total_vehicles} vehicles | ${r.inference_ms}ms | ${r.device}`;
                if (counts) {
                    const c = r.category_counts || {};
                    counts.innerHTML = [
                        ["Cars", c.car ?? 0],
                        ["Moto", c.motorcycle ?? 0],
                        ["Buses", c.bus ?? 0],
                        ["Trucks", c.truck ?? 0],
                    ].map(([lbl, val]) => `
                        <div style="background:var(--bg-surface);border:1px solid var(--border-subtle);border-radius:8px;padding:6px;text-align:center;">
                            <div style="font-size:10px;color:var(--text-muted);text-transform:uppercase;">${lbl}</div>
                            <div class="mono" style="font-size:16px;font-weight:700;">${val}</div>
                        </div>
                    `).join("");
                }
                window.TrafficApp.toast(`Detected ${r.total_vehicles} vehicle(s) with YOLOv8.`, "success");
                window.TrafficApp.fetchOverview();
            } else {
                window.TrafficApp.toast(data.error || "Image inference failed.", "error");
            }
        } catch (_err) {
            window.TrafficApp.toast("Network error uploading image.", "error");
        }
    }

    document.addEventListener("DOMContentLoaded", () => {
        const btnDemo = document.getElementById("btnStartDemo");
        if (btnDemo) btnDemo.addEventListener("click", () => window.TrafficApp.startDemo());

        const btnWebcam = document.getElementById("btnStartWebcam");
        if (btnWebcam) {
            btnWebcam.addEventListener("click", async () => {
                const idx = parseInt((document.getElementById("webcamIndex") || {}).value || "0", 10);
                const res = await fetch("/api/monitoring/start_webcam", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({ camera_index: idx }),
                });
                const data = await res.json();
                if (res.ok && data.ok) {
                    window.TrafficApp.toast(`Starting webcam #${idx} with YOLOv8...`, "info");
                    if (data.state) window.TrafficApp.applyState(data.state);
                } else {
                    window.TrafficApp.toast(data.error || "Unable to start webcam.", "error");
                }
            });
        }

        const btnStop = document.getElementById("btnStopStream");
        if (btnStop) {
            btnStop.addEventListener("click", async () => {
                const res = await fetch("/api/monitoring/stop", { method: "POST" });
                const data = await res.json();
                if (res.ok && data.ok) {
                    window.TrafficApp.toast("Stream processing stopped and resources released.", "info");
                    if (data.state) window.TrafficApp.applyState(data.state);
                }
            });
        }

        wireDropzone("videoDropzone", "videoFileInput", uploadVideo);
        wireDropzone("imageDropzone", "imageFileInput", uploadImage);
    });

    window.MonitoringUI = { update: updateMonitoring };
})();
