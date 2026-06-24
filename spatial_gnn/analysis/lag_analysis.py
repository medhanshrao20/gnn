"""Lag vs bearing physical credibility analysis."""

import logging
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd

from constants import STATION_ORDER

log = logging.getLogger("spatial_gnn")


def bearing_deg(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlon = lon2 - lon1
    x = np.sin(dlon) * np.cos(lat2)
    y = np.cos(lat1) * np.sin(lat2) - np.sin(lat1) * np.cos(lat2) * np.cos(dlon)
    return (np.degrees(np.arctan2(x, y)) + 360) % 360


def _angle_diff(a: float, b: float) -> float:
    diff = abs(a - b) % 360
    return min(diff, 360 - diff)


def run_lag_analysis(
    station_dfs: Dict[str, pd.DataFrame],
    config: Dict[str, Any],
) -> pd.DataFrame:
    base = Path(__file__).resolve().parent.parent
    output_dir = base / config["output_dir"]
    proc_dir = output_dir / "processed"
    analysis_dir = output_dir / "analysis"
    analysis_dir.mkdir(parents=True, exist_ok=True)

    best_lag = pd.read_csv(proc_dir / "best_lag.csv", index_col="station")
    best_lag_strength = pd.read_csv(proc_dir / "best_lag_strength.csv", index_col="station")
    node_features = pd.read_csv(proc_dir / "node_features.csv", index_col="station")
    coords = pd.read_csv(base / config["coords_file"]).set_index("station")

    threshold = config.get("lag_significance_threshold", 0.3)
    wind_tol = config.get("wind_bearing_tolerance_deg", 45)

    rows = []
    for src in STATION_ORDER:
        for dst in STATION_ORDER:
            if src == dst:
                continue
            lag = int(best_lag.loc[src, dst])
            strength = float(best_lag_strength.loc[src, dst])
            significant = abs(strength) >= threshold

            lat1, lon1 = coords.loc[src, "latitude"], coords.loc[src, "longitude"]
            lat2, lon2 = coords.loc[dst, "latitude"], coords.loc[dst, "longitude"]
            bearing = bearing_deg(lat1, lon1, lat2, lon2)
            mean_wind = float(node_features.loc[src, "wind_from_direction_circ_mean"])
            diff = _angle_diff(bearing, mean_wind)
            physically_credible = significant and diff < wind_tol

            rows.append(
                {
                    "source_station": src,
                    "target_station": dst,
                    "best_lag_steps": lag,
                    "lag_strength": strength,
                    "bearing_deg": bearing,
                    "mean_wind_dir_deg": mean_wind,
                    "angle_diff": diff,
                    "physically_credible": physically_credible,
                }
            )

    df = pd.DataFrame(rows)
    df.to_csv(analysis_dir / "lag_bearing_check.csv", index=False)
    credible_count = int(df["physically_credible"].sum())
    log.info("Lag analysis complete: %d physically credible pairs", credible_count)
    return df
