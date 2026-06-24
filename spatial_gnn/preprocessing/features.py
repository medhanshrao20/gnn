"""Node feature extraction for spatial GNN."""

import logging
import re
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

from constants import STATION_ORDER, FEATURE_COLUMNS

log = logging.getLogger("spatial_gnn")


def circular_mean_deg(degrees_series: pd.Series) -> float:
    rad = np.radians(degrees_series.dropna())
    if len(rad) == 0:
        return np.nan
    return np.degrees(np.arctan2(np.mean(np.sin(rad)), np.mean(np.cos(rad)))) % 360


def circular_std_deg(degrees_series: pd.Series) -> float:
    rad = np.radians(degrees_series.dropna())
    if len(rad) == 0:
        return np.nan
    R = np.sqrt(np.mean(np.cos(rad)) ** 2 + np.mean(np.sin(rad)) ** 2)
    R = max(R, 1e-10)
    return np.degrees(np.sqrt(-2 * np.log(R)))


def find_latest_cleaned_dir(results_dir: str) -> Optional[Path]:
    base = Path(results_dir)
    if not base.is_absolute():
        base = Path(__file__).resolve().parent.parent / results_dir
    base = base.resolve()
    if not base.exists():
        return None
    pattern = re.compile(r"^run_\d{8}_\d{6}$")
    runs = sorted(
        [d for d in base.iterdir() if d.is_dir() and pattern.match(d.name)],
        key=lambda p: p.name,
    )
    return runs[-1] if runs else None


def _compute_station_features(df: pd.DataFrame, config: Dict[str, Any]) -> pd.Series:
    row = {}
    for feat in config.get("linear_features", []):
        if feat in df.columns:
            s = pd.to_numeric(df[feat], errors="coerce")
            row[f"{feat}_mean"] = s.mean()
            row[f"{feat}_std"] = s.std()
        else:
            row[f"{feat}_mean"] = np.nan
            row[f"{feat}_std"] = np.nan

    wind_col = "wind_from_direction"
    if wind_col in df.columns:
        s = pd.to_numeric(df[wind_col], errors="coerce")
        row["wind_from_direction_circ_mean"] = circular_mean_deg(s)
        row["wind_from_direction_circ_std"] = circular_std_deg(s)
    else:
        row["wind_from_direction_circ_mean"] = np.nan
        row["wind_from_direction_circ_std"] = np.nan

    if config.get("include_wind_speed_quantiles", True) and "wind_speed" in df.columns:
        ws = pd.to_numeric(df["wind_speed"], errors="coerce").dropna()
        row["wind_speed_p10"] = ws.quantile(0.10) if len(ws) else np.nan
        row["wind_speed_p90"] = ws.quantile(0.90) if len(ws) else np.nan
    else:
        row["wind_speed_p10"] = np.nan
        row["wind_speed_p90"] = np.nan

    return pd.Series(row)


def _validate_node_features(features_df: pd.DataFrame, expected_rows: int = None) -> None:
    n_rows = expected_rows or len(STATION_ORDER)
    assert features_df.shape == (n_rows, len(FEATURE_COLUMNS)), (
        f"Expected shape ({n_rows}, {len(FEATURE_COLUMNS)}), got {features_df.shape}"
    )
    assert not features_df.isna().all(axis=1).any(), "Found all-NaN rows"

    circ_mean = features_df["wind_from_direction_circ_mean"]
    valid = circ_mean.notna()
    if valid.any():
        assert (circ_mean[valid] >= 0).all() and (circ_mean[valid] < 360).all()

    for idx in features_df.index:
        p10 = features_df.loc[idx, "wind_speed_p10"]
        mean = features_df.loc[idx, "wind_speed_mean"]
        p90 = features_df.loc[idx, "wind_speed_p90"]
        if pd.notna(p10) and pd.notna(mean) and pd.notna(p90):
            assert p10 <= mean <= p90, f"Quantile order violated for {idx}"


def build_node_features(
    station_dfs: Dict[str, pd.DataFrame],
    config: Dict[str, Any],
    station_order: Optional[list] = None,
) -> pd.DataFrame:
    """Build (13, 12) node feature matrix and save to results/processed/node_features.csv."""
    base = Path(__file__).resolve().parent.parent
    out_dir = base / config["output_dir"] / "processed"
    out_dir.mkdir(parents=True, exist_ok=True)

    order = station_order or STATION_ORDER
    rows = []
    for station in order:
        if station in station_dfs and station_dfs[station] is not None:
            row = _compute_station_features(station_dfs[station], config)
            row.name = station
            rows.append(row)
        else:
            log.warning("Station %s missing - filling row with zeros", station)
            rows.append(pd.Series(0.0, index=FEATURE_COLUMNS, name=station))

    features_df = pd.DataFrame(rows).reindex(columns=FEATURE_COLUMNS)
    features_df.index.name = "station"
    features_df = features_df.fillna(0.0)

    _validate_node_features(features_df, expected_rows=len(order))
    if len(order) == len(STATION_ORDER):
        out_path = out_dir / "node_features.csv"
        features_df.to_csv(out_path)
        log.info("Saved node features to %s", out_path)
    else:
        out_path = out_dir / "node_features.csv"
        features_df.to_csv(out_path)
    return features_df
