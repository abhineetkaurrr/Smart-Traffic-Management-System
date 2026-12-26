/* Signal visualization, countdown timer, upcoming phases, and override controls */

(function () {
    const DIRECTIONS = ["NORTH", "EAST", "SOUTH", "WEST"];

    function setText(id, val) {
        const el = document.getElementById(id);
        if (el) el.textContent = val;
    }

    function updateIntersectionWidget(signals, laneCounts) {
        if (!signals) return;
        const states = signals.signal_states || {};
        const waits = (signals.waiting && signals.waiting.current_wait_seconds) || {};

        const phase = signals.phase || "GREEN";
        setText("centerPhaseLabel", phase.replace("_", " "));
        setText("centerActiveDir", phase === "ALL_RED" || phase === "SAFE_STOP" ? "ALL RED" : (signals.active_direction || "-"));

        const timerEl = document.getElementById("centerTimer");
        if (timerEl) {
            timerEl.textContent = phase === "SAFE_STOP" ? "HOLD" : `${Math.ceil(signals.remaining_seconds ?? 0)}s`;
            timerEl.className = `center-timer mono ${phase}`;
        }

        DIRECTIONS.forEach((d) => {
            const color = states[d] || "RED";
            ["RED", "YELLOW", "GREEN"].forEach((lamp) => {
                const el = document.getElementById(`lamp-${d}-${lamp}`);
                if (el) el.classList.toggle("on", lamp === color);
            });
            setText(`podCount-${d}`, laneCounts ? (laneCounts[d] ?? 0) : 0);
            setText(`podWait-${d}`, `Wait: ${Math.round(waits[d] ?? 0)}s`);
        });
    }

    function updateUpcomingPhases(signals) {
        const listEl = document.getElementById("upcomingPhasesList");
        if (!listEl || !signals) return;
        const phases = signals.upcoming_phases || [];
        if (signals.safe_stop_active) {
            listEl.innerHTML = `<div class="badge badge-red" style="width:100%;justify-content:center;padding:12px;">SAFE STOP ACTIVE — ALL SIGNALS HELD RED</div>`;
            return;
        }
        if (!phases.length) {
            listEl.innerHTML = `<p class="card-subtitle">No pending phases.</p>`;
            return;
        }
        listEl.innerHTML = phases.map((p) => `
            <div class="phase-item">
                <div style="display:flex;align-items:center;gap:10px;">
                    <span class="phase-order">${p.order}</span>
                    <div>
                        <div style="font-weight:600;font-size:13px;">${p.direction}
                            ${p.overdue ? `<span class="badge badge-red" style="margin-left:6px;padding:2px 6px;font-size:9px;">OVERDUE</span>` : ""}
                        </div>
                        <div style="font-size:11.5px;color:var(--text-muted);">Score: ${p.priority_score.toFixed(2)} &bull; Wait: ${Math.round(p.waiting_seconds)}s</div>
                    </div>
                </div>
                <span class="badge badge-green mono">${p.estimated_green_seconds}s GREEN</span>
            </div>
        `).join("");
    }

    function updateSignalsPage(signals) {
        if (!signals) return;
        setText("sigReasonText", signals.last_reason || "");
        setText("sigModeBadge", (signals.mode || "ADAPTIVE").replace("_", " "));

        const safetyBadge = document.getElementById("sigSafetyBadge");
        if (safetyBadge) {
            safetyBadge.textContent = signals.safety_verified ? "SAFETY OK" : "CHECK SAFETY";
            safetyBadge.className = signals.safety_verified ? "badge badge-green" : "badge badge-red";
        }

        const cfg = signals.config;
        if (cfg) {
            setText(
                "sigTimingConfig",
                `Min ${cfg.min_green_seconds}s | Max ${cfg.max_green_seconds}s | Y ${cfg.yellow_seconds}s | AR ${cfg.all_red_seconds}s | MaxWait ${cfg.max_wait_seconds}s`
            );
        }

        const waits = signals.waiting || {};
        const curr = waits.current_wait_seconds || {};
        const avg = waits.average_wait_seconds || {};
        const cycles = signals.green_cycles || {};
        const totals = signals.green_allocation_seconds || {};
        const states = signals.signal_states || {};

        DIRECTIONS.forEach((d) => {
            const stEl = document.getElementById(`waitSigState-${d}`);
            if (stEl) {
                const s = states[d] || "RED";
                stEl.textContent = s;
                stEl.className = `badge ${s === "GREEN" ? "badge-green" : (s === "YELLOW" ? "badge-amber" : "badge-red")}`;
            }
            setText(`waitCurr-${d}`, `${(curr[d] ?? 0).toFixed(1)}s`);
            setText(`waitAvg-${d}`, `${(avg[d] ?? 0).toFixed(1)}s`);
            setText(`waitCycles-${d}`, cycles[d] ?? 0);
            setText(`waitGreenTotal-${d}`, `${Math.round(totals[d] ?? 0)}s`);
        });

        const tbody = document.getElementById("signalHistoryTableBody");
        if (tbody) {
            const hist = signals.recent_history || [];
            if (!hist.length) {
                tbody.innerHTML = `<tr><td colspan="8" style="text-align:center;color:var(--text-muted);">No signal transitions logged yet.</td></tr>`;
            } else {
                tbody.innerHTML = hist.map((h) => {
                    const ts = (h.timestamp || "").slice(11, 19);
                    return `
                        <tr>
                            <td class="mono">${ts}</td>
                            <td>${h.from_direction || "-"}</td>
                            <td><strong>${h.to_direction || "ALL"}</strong></td>
                            <td><span class="badge ${h.to_phase === "GREEN" ? "badge-green" : (h.to_phase === "YELLOW" ? "badge-amber" : "badge-red")}">${h.from_phase} &rarr; ${h.to_phase}</span></td>
                            <td class="mono">${h.duration_seconds}s</td>
                            <td><span class="badge badge-muted">${h.mode}</span></td>
                            <td class="mono">${(h.wait_time_at_switch ?? 0).toFixed(1)}s</td>
                            <td style="color:var(--text-secondary);font-size:11.5px;">${h.reason || ""}</td>
                        </tr>
                    `;
                }).join("");
            }
        }
    }

    async function override(direction) {
        const durEl = document.getElementById("overrideDuration");
        const dur = durEl && durEl.value ? parseInt(durEl.value, 10) : null;
        try {
            const res = await fetch("/api/signals/override", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ direction, duration_seconds: dur }),
            });
            const data = await res.json();
            if (res.ok && data.ok) {
                window.TrafficApp.toast(
                    `Safe manual override queued for ${direction} (via yellow & all-red).`,
                    "info"
                );
                window.TrafficApp.fetchOverview();
            } else {
                window.TrafficApp.toast(data.error || "Override rejected.", "error");
            }
        } catch (_err) {
            window.TrafficApp.toast("Network error sending manual override.", "error");
        }
    }

    window.SignalUI = {
        update(state) {
            updateIntersectionWidget(state.signals, state.lane_counts);
            updateUpcomingPhases(state.signals);
            updateSignalsPage(state.signals);
        },
        override,
    };
})();
