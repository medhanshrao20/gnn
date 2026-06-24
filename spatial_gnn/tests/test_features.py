"""Tests for node feature extraction."""

import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from preprocessing.features import build_node_features, circular_mean_deg


def test_circular_mean_wraparound():
    result = circular_mean_deg(pd.Series([350, 10]))
    assert abs(result - 0.0) < 5.0 or abs(result - 360.0) < 5.0


def test_build_node_features_shape(tmp_path):
    config = {
        "output_dir": str(tmp_path / "outputs"),
        "linear_features": ["air_temperature", "relative_humidity", "wind_speed", "dew_point_temperature"],
        "include_wind_speed_quantiles": True,
    }
    stations = ["S1", "S2", "S3"]
    rng = np.random.default_rng(42)
    station_dfs = {}
    for s in stations:
        n = 100
        station_dfs[s] = pd.DataFrame(
            {
                "time": pd.date_range("2020-01-01", periods=n, freq="h"),
                "air_temperature": rng.normal(10, 2, n),
                "relative_humidity": rng.uniform(40, 90, n),
                "wind_speed": rng.uniform(1, 15, n),
                "dew_point_temperature": rng.normal(5, 2, n),
                "wind_from_direction": rng.uniform(0, 360, n),
            }
        )
    result = build_node_features(station_dfs, config, station_order=stations)
    assert result.shape == (3, 12)


def test_missing_station_fills_zeros(tmp_path, caplog):
    caplog.set_level(logging.WARNING)
    config = {
        "output_dir": str(tmp_path / "outputs"),
        "linear_features": ["air_temperature", "relative_humidity", "wind_speed", "dew_point_temperature"],
        "include_wind_speed_quantiles": True,
    }
    station_dfs = {
        "S1": pd.DataFrame(
            {
                "air_temperature": [10.0],
                "relative_humidity": [50.0],
                "wind_speed": [5.0],
                "dew_point_temperature": [3.0],
                "wind_from_direction": [180.0],
            }
        ),
    }
    result = build_node_features(station_dfs, config, station_order=["S1", "S2"])
    assert result.loc["S2"].sum() == 0.0
    assert any("missing" in r.message.lower() for r in caplog.records)
