"""End-to-end pipeline test with mock data."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from preprocessing.correlation import build_correlation_matrices
from preprocessing.distance import build_distance_matrix
from preprocessing.features import build_node_features


MOCK_STATIONS = ["S1", "S2", "S3"]


def _make_mock_data(tmp_path):
    output_dir = tmp_path / "outputs"
    output_dir.mkdir(parents=True)
    coords_path = tmp_path / "coords.csv"
    pd.DataFrame(
        {
            "station": MOCK_STATIONS,
            "latitude": [60.0, 61.0, 59.5],
            "longitude": [2.0, 3.0, 1.5],
            "sea_area": ["North Sea"] * 3,
            "platform_type": ["Fixed"] * 3,
        }
    ).to_csv(coords_path, index=False)

    rng = np.random.default_rng(42)
    n = 120
    station_dfs = {}
    for i, s in enumerate(MOCK_STATIONS):
        t = pd.date_range("2020-01-01", periods=n, freq="h")
        base_temp = 10 + i
        station_dfs[s] = pd.DataFrame(
            {
                "time": t,
                "air_temperature": base_temp + rng.normal(0, 1, n),
                "relative_humidity": rng.uniform(50, 80, n),
                "wind_speed": rng.uniform(2, 12, n),
                "dew_point_temperature": base_temp - 3 + rng.normal(0, 0.5, n),
                "wind_from_direction": (180 + i * 30 + rng.normal(0, 10, n)) % 360,
            }
        )

    config = {
        "output_dir": str(output_dir),
        "coords_file": str(coords_path),
        "linear_features": [
            "air_temperature",
            "relative_humidity",
            "wind_speed",
            "dew_point_temperature",
        ],
        "include_wind_speed_quantiles": True,
        "max_lag_steps": 3,
        "correlation_method": "pearson",
        "min_shared_rows_for_correlation": 10,
        "random_seed": 42,
    }
    return config, station_dfs


def test_end_to_end_pipeline(tmp_path):
    config, station_dfs = _make_mock_data(tmp_path)
    build_node_features(station_dfs, config, station_order=MOCK_STATIONS)
    build_distance_matrix(
        config,
        coords_df=pd.read_csv(config["coords_file"]).set_index("station"),
        station_order=MOCK_STATIONS,
    )
    build_correlation_matrices(station_dfs, config, station_order=MOCK_STATIONS)

    proc = Path(config["output_dir"]) / "processed"
    expected = [
        proc / "node_features.csv",
        proc / "distance_matrix.csv",
        proc / "best_lag.csv",
        proc / "best_lag_strength.csv",
        proc / "correlation_air_temperature.csv",
    ]
    for p in expected:
        assert p.exists(), f"Missing {p}"

    summary = {
        "station_count": len(MOCK_STATIONS),
        "node_features_shape": list(pd.read_csv(proc / "node_features.csv").shape),
    }
    reports_dir = Path(config["output_dir"]) / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    summary_path = reports_dir / "spatial_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f)
    with open(summary_path, encoding="utf-8") as f:
        loaded = json.load(f)
    assert loaded["station_count"] == 3
