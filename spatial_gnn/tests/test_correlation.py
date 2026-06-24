"""Tests for cross-station correlation."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from analysis.lag_analysis import bearing_deg
from preprocessing.correlation import align_stations, best_lag


def test_align_stations_inner_join():
    order = ["A", "B", "C"]
    station_dfs = {
        "A": pd.DataFrame({"time": [1, 2, 3], "x": [1.0, 2.0, np.nan]}),
        "B": pd.DataFrame({"time": [1, 2, 4], "x": [1.0, 2.0, 4.0]}),
        "C": pd.DataFrame({"time": [1, 2], "x": [1.0, 2.0]}),
    }
    aligned = align_stations(station_dfs, "x", station_order=order)
    assert len(aligned) == 2
    assert list(aligned.columns) == order


def test_lagged_correlation_shift():
    n = 100
    t = np.linspace(0, 20, n)
    series_a = pd.Series(np.sin(t))
    series_b = series_a.shift(3)
    lag, strength = best_lag(series_a, series_b, max_lag=6)
    assert lag == 3
    assert strength > 0.99


def test_bearing_north():
    bearing = bearing_deg(60.0, 2.0, 61.0, 2.0)
    assert abs(bearing - 0.0) < 1.0 or abs(bearing - 360.0) < 1.0
