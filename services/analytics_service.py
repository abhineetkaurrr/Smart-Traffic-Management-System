"""Analytics aggregation and CSV export service using Pandas."""

from __future__ import annotations

import io
from typing import Any, Optional

import pandas as pd

from config import Config
from database.db_manager import DatabaseManager


class AnalyticsService:
    """Computes aggregated traffic statistics and downloadable CSV reports."""

    def __init__(self, db_manager: DatabaseManager) -> None:
        self.db = db_manager

    def get_summary(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        live_state: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        detections = self.db.query_detections(start_date, end_date, limit=500)
        densities = self.db.query_density(start_date, end_date, limit=800)
        signals = self.db.query_signal_history(start_date, end_date, limit=300)

        # Category distribution
        category_totals = {name: 0 for name in Config.VEHICLE_CLASSES.values()}
        total_records = len(detections)
        avg_fps = 0.0
        peak_vehicles = 0
        if detections:
            df_det = pd.DataFrame(detections)
            # Use max cumulative or sum across image runs cleanly
            category_totals["car"] = int(df_det["cars"].sum())
            category_totals["motorcycle"] = int(df_det["motorcycles"].sum())
            category_totals["bus"] = int(df_det["buses"].sum())
            category_totals["truck"] = int(df_det["trucks"].sum())
            avg_fps = round(float(df_det["fps"].mean()), 1)
            peak_vehicles = int(df_det["total_vehicles"].max())
        elif live_state:
            cat = live_state.get("category_counts", {})
            for k in category_totals:
                category_totals[k] = int(cat.get(k, 0))
            avg_fps = float(live_state.get("fps", 0.0))
            peak_vehicles = int(live_state.get("total_vehicles", 0))

        # Per-direction average density & waiting time
        avg_density_by_dir = {d: 0.0 for d in Config.DIRECTIONS}
        avg_wait_by_dir = {d: 0.0 for d in Config.DIRECTIONS}
        if densities:
            df_den = pd.DataFrame(densities)
            for d in Config.DIRECTIONS:
                sub = df_den[df_den["direction"] == d]
                if not sub.empty:
                    avg_density_by_dir[d] = round(float(sub["density_percent"].mean()), 1)
                    avg_wait_by_dir[d] = round(float(sub["waiting_time_seconds"].mean()), 2)
        elif live_state:
            lanes = live_state.get("density", {}).get("lanes", {})
            waits = live_state.get("signals", {}).get("waiting", {}).get("average_wait_seconds", {})
            for d in Config.DIRECTIONS:
                avg_density_by_dir[d] = float(lanes.get(d, {}).get("density_percent", 0.0))
                avg_wait_by_dir[d] = float(waits.get(d, 0.0))

        # Green allocation statistics from signal history
        green_allocation = {d: 0.0 for d in Config.DIRECTIONS}
        green_cycles = {d: 0 for d in Config.DIRECTIONS}
        if signals:
            df_sig = pd.DataFrame(signals)
            green_rows = df_sig[df_sig["to_phase"] == "GREEN"]
            for d in Config.DIRECTIONS:
                sub = green_rows[green_rows["to_direction"] == d]
                if not sub.empty:
                    green_allocation[d] = round(float(sub["duration_seconds"].sum()), 1)
                    green_cycles[d] = int(len(sub))
        elif live_state:
            sig = live_state.get("signals", {})
            ga = sig.get("green_allocation_seconds", {})
            gc = sig.get("green_cycles", {})
            for d in Config.DIRECTIONS:
                green_allocation[d] = float(ga.get(d, 0.0))
                green_cycles[d] = int(gc.get(d, 0))

        # Timeseries for Chart.js
        timeseries = {
            "labels": [],
            "total_vehicles": [],
            "north": [],
            "east": [],
            "south": [],
            "west": [],
        }
        for row in detections[-60:]:
            ts = str(row.get("timestamp", ""))
            short_ts = ts[11:19] if len(ts) >= 19 else ts
            timeseries["labels"].append(short_ts)
            timeseries["total_vehicles"].append(int(row.get("total_vehicles", 0)))
            timeseries["north"].append(int(row.get("north_count", 0)))
            timeseries["east"].append(int(row.get("east_count", 0)))
            timeseries["south"].append(int(row.get("south_count", 0)))
            timeseries["west"].append(int(row.get("west_count", 0)))

        return {
            "record_count": total_records,
            "avg_fps": avg_fps,
            "peak_vehicles": peak_vehicles,
            "category_distribution": category_totals,
            "avg_density_by_direction": avg_density_by_dir,
            "avg_wait_by_direction": avg_wait_by_dir,
            "green_allocation_seconds": green_allocation,
            "green_cycles": green_cycles,
            "timeseries": timeseries,
            "signal_history": signals[:60],
            "total_signal_switches": len(signals),
        }

    def export_csv(
        self,
        dataset: str = "detections",
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> tuple[str, str]:
        """Return (filename, csv_content) for the requested traffic dataset."""
        dataset = (dataset or "detections").lower().strip()
        if dataset == "density":
            rows = self.db.query_density(start_date, end_date, limit=5000)
            columns = [
                "timestamp", "data_source", "direction", "vehicle_count",
                "density_percent", "level", "waiting_time_seconds", "avg_wait_seconds",
            ]
            filename = "traffic_density_report.csv"
        elif dataset == "signals":
            rows = self.db.query_signal_history(start_date, end_date, limit=5000)
            columns = [
                "timestamp", "from_direction", "to_direction", "from_phase",
                "to_phase", "duration_seconds", "mode", "wait_time_at_switch", "reason",
            ]
            filename = "signal_history_report.csv"
        else:
            rows = self.db.query_detections(start_date, end_date, limit=5000)
            columns = [
                "timestamp", "data_source", "mode", "total_vehicles",
                "cars", "motorcycles", "buses", "trucks",
                "north_count", "east_count", "south_count", "west_count", "fps",
            ]
            filename = "vehicle_detections_report.csv"

        df = pd.DataFrame(rows) if rows else pd.DataFrame(columns=columns)
        for col in columns:
            if col not in df.columns:
                df[col] = ""
        buf = io.StringIO()
        df[columns].to_csv(buf, index=False)
        return filename, buf.getvalue()
