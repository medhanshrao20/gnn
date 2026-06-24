"""Tests for geographic distance matrix."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from preprocessing.distance import haversine, build_distance_matrix


def test_haversine_london_paris():
    dist = haversine(51.5, 0, 48.9, 2.3)
    assert 300 < dist < 380


def test_build_distance_matrix_symmetric(tmp_path):
    stations = ["A", "B", "C"]
    coords = pd.DataFrame(
        {
            "latitude": [60.0, 61.0, 59.0],
            "longitude": [2.0, 3.0, 1.5],
        },
        index=stations,
    )
    config = {"output_dir": str(tmp_path / "outputs")}
    dist_df = build_distance_matrix(config, coords_df=coords, station_order=stations)
    assert np.allclose(np.diag(dist_df.values), 0.0)
    assert np.abs(dist_df.values - dist_df.values.T).max() < 1e-6
