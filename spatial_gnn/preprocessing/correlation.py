"""Cross-station correlation and lag analysis."""

import logging
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd

from constants import STATION_ORDER, CORRELATION_FEATURES

log = logging.getLogger("spatial_gnn")


def align_stations(
    station_dfs: Dict[str, pd.DataFrame], feature: str, station_order: list = None
) -> pd.DataFrame:
    order = station_order or STATION_ORDER
    series = {}
    for name in order:
        if name in station_dfs and feature in station_dfs[name].columns:
            df = station_dfs[name]
            if "time" in df.columns:
                s = df.set_index("time")[feature]
            else:
                s = df[feature]
            series[name] = pd.to_numeric(s, errors="coerce")
        else:
            series[name] = pd.Series(dtype=float, name=name)
    wide_df = pd.DataFrame(series).dropna()
    return wide_df


def pairwise_correlation(aligned_df: pd.DataFrame, method: str = "pearson") -> pd.DataFrame:
    if aligned_df.empty:
        return pd.DataFrame()
    return aligned_df.corr(method=method)


def lagged_correlation(
    series_a: pd.Series, series_b: pd.Series, max_lag: int = 6
) -> Dict[int, float]:
    results = {}
    for lag in range(-max_lag, max_lag + 1):
        if lag < 0:
            a, b = series_a.iloc[-lag:], series_b.iloc[:lag]
        elif lag > 0:
            a, b = series_a.iloc[:-lag], series_b.iloc[lag:]
        else:
            a, b = series_a, series_b
        a = pd.to_numeric(a, errors="coerce").reset_index(drop=True)
        b = pd.to_numeric(b, errors="coerce").reset_index(drop=True)
        mask = a.notna() & b.notna()
        a, b = a[mask], b[mask]
        if len(a) > 1:
            corr = float(np.corrcoef(a, b)[0, 1])
            if np.isfinite(corr):
                results[lag] = corr
    return results


def best_lag(
    series_a: pd.Series, series_b: pd.Series, max_lag: int = 6
) -> Tuple[int, float]:
    results = lagged_correlation(series_a, series_b, max_lag)
    if not results:
        return 0, np.nan
    best = max(results, key=lambda k: abs(results[k]))
    return best, results[best]


def build_correlation_matrices(
    station_dfs: Dict[str, pd.DataFrame],
    config: Dict[str, Any],
    station_order: list = None,
) -> Dict[str, pd.DataFrame]:
    """Compute correlation matrices, best lag, and best lag strength."""
    order = station_order or STATION_ORDER
    base = Path(__file__).resolve().parent.parent
    out_dir = base / config["output_dir"] / "processed"
    out_dir.mkdir(parents=True, exist_ok=True)

    max_lag = config.get("max_lag_steps", 6)
    method = config.get("correlation_method", "pearson")
    min_shared = config.get("min_shared_rows_for_correlation", 50)

    corr_mats = {}
    for feature in CORRELATION_FEATURES:
        aligned = align_stations(station_dfs, feature)
        if len(aligned) < min_shared:
            log.warning(
                "Only %d shared rows for feature %s (min %d)",
                len(aligned),
                feature,
                min_shared,
            )
        corr = pairwise_correlation(aligned, method=method)
        corr = corr.reindex(index=order, columns=order).fillna(0.0)
        corr_values = corr.to_numpy(copy=True)
        np.fill_diagonal(corr_values, 1.0)
        corr = pd.DataFrame(corr_values, index=order, columns=order)
        corr.index.name = "station"
        corr_mats[feature] = corr
        corr.to_csv(out_dir / f"correlation_{feature}.csv")
        np.testing.assert_allclose(np.diag(corr.values), 1.0, atol=1e-6)
        assert corr.values[~np.isnan(corr.values)].min() >= -1 - 1e-6
        assert corr.values[~np.isnan(corr.values)].max() <= 1 + 1e-6

    n = len(order)
    best_lag_mat = np.zeros((n, n), dtype=int)
    best_lag_strength_mat = np.zeros((n, n), dtype=float)

    # Pre-align features outside the loops to avoid redundant alignment calculations
    pre_aligned = {
        feature: align_stations(station_dfs, feature)
        for feature in ("wind_speed", "air_temperature")
    }

    for i, s_a in enumerate(order):
        for j, s_b in enumerate(order):
            if i == j:
                best_lag_mat[i, j] = 0
                best_lag_strength_mat[i, j] = 1.0
                continue
            lag_results = {}
            for feature in ("wind_speed", "air_temperature"):
                aligned = pre_aligned[feature]
                if len(aligned) < 2:
                    continue
                if s_a not in aligned.columns or s_b not in aligned.columns:
                    continue
                if len(aligned) < min_shared:
                    log.warning(
                        "Pair %s-%s feature %s: only %d shared rows",
                        s_a,
                        s_b,
                        feature,
                        len(aligned),
                    )
                lag, strength = best_lag(aligned[s_a], aligned[s_b], max_lag)
                lag_results[feature] = (lag, strength)
            if lag_results:
                lags = [v[0] for v in lag_results.values()]
                strengths = [v[1] for v in lag_results.values() if pd.notna(v[1])]
                best_lag_mat[i, j] = int(round(np.mean(lags)))
                best_lag_strength_mat[i, j] = float(np.mean(strengths)) if strengths else 0.0
            else:
                best_lag_mat[i, j] = 0
                best_lag_strength_mat[i, j] = 0.0

    best_lag_df = pd.DataFrame(best_lag_mat, index=order, columns=order)
    best_lag_strength_df = pd.DataFrame(
        best_lag_strength_mat, index=order, columns=order
    )
    best_lag_df.index.name = "station"
    best_lag_strength_df.index.name = "station"
    assert best_lag_df.values.min() >= -max_lag
    assert best_lag_df.values.max() <= max_lag

    best_lag_df.to_csv(out_dir / "best_lag.csv")
    best_lag_strength_df.to_csv(out_dir / "best_lag_strength.csv")

    log.info("Saved correlation matrices and lag results to %s", out_dir)
    return {
        "correlations": corr_mats,
        "best_lag": best_lag_df,
        "best_lag_strength": best_lag_strength_df,
    }
