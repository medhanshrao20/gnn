"""Geographic distance matrix for spatial GNN."""

import logging
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd

from constants import STATION_ORDER

log = logging.getLogger("spatial_gnn")


def haversine(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    R = 6371.0
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 2 * R * np.arcsin(np.sqrt(a))


def build_distance_matrix(
    config: Dict[str, Any],
    coords_df: pd.DataFrame = None,
    station_order: list = None,
) -> pd.DataFrame:
    """Build symmetric 13x13 Haversine distance matrix in km."""
    base = Path(__file__).resolve().parent.parent
    if coords_df is None:
        coords_path = base / config["coords_file"]
        coords_df = pd.read_csv(coords_path)
        coords_df = coords_df.set_index("station")

    stations = station_order or STATION_ORDER
    coords_df = coords_df.reindex(stations)
    n = len(stations)
    dist = np.zeros((n, n))

    for i, s1 in enumerate(stations):
        for j, s2 in enumerate(stations):
            if i == j:
                continue
            lat1, lon1 = coords_df.loc[s1, "latitude"], coords_df.loc[s1, "longitude"]
            lat2, lon2 = coords_df.loc[s2, "latitude"], coords_df.loc[s2, "longitude"]
            dist[i, j] = haversine(lat1, lon1, lat2, lon2)

    dist_df = pd.DataFrame(dist, index=stations, columns=stations)
    dist_df.index.name = "station"

    np.testing.assert_allclose(np.diag(dist_df.values), 0.0, atol=1e-6)
    assert np.abs(dist_df.values - dist_df.values.T).max() < 1e-6
    off_diag = dist_df.values[~np.eye(n, dtype=bool)]
    assert (off_diag > 0).all()
    assert off_diag.max() < 2000

    out_dir = base / config["output_dir"] / "processed"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "distance_matrix.csv"
    dist_df.to_csv(out_path)
    log.info("Saved distance matrix to %s", out_path)
    return dist_df
