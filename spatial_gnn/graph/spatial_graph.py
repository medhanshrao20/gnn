"""Spatial graph construction for station-level GNN."""

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler

try:
    from torch_geometric.data import Data
except ImportError:
    class Data:
        """Small fallback so preprocessing and dense-PyTorch training can still run."""

        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

from constants import STATION_ORDER, CORRELATION_FEATURES

log = logging.getLogger("spatial_gnn")


def build_knn_graph(matrix_df: pd.DataFrame, k: int, use_smallest: bool = True) -> List[Tuple[str, str]]:
    edges = []
    for station in matrix_df.index:
        row = matrix_df.loc[station].drop(station)
        if use_smallest:
            neighbors = row.nsmallest(k).index
        else:
            neighbors = row.nlargest(k).index
        for neighbor in neighbors:
            edges.append((station, neighbor))
    return edges


def edge_weight(distance_km: float, mean_abs_corr: float, scale_km: float = 200.0) -> float:
    distance_decay = np.exp(-distance_km / scale_km)
    safe_corr = max(float(mean_abs_corr), 1e-6)
    return float(distance_decay * safe_corr)


def data_to_adj(data: Data, n_nodes: int = 13) -> torch.Tensor:
    A = torch.zeros(n_nodes, n_nodes)
    src, dst = data.edge_index
    A[src, dst] = data.edge_attr
    return A


def load_processed_graph_inputs(config: Dict[str, Any]) -> Dict[str, pd.DataFrame]:
    base = Path(__file__).resolve().parent.parent
    proc = base / config["output_dir"] / "processed"
    inputs = {
        "node_features": pd.read_csv(proc / "node_features.csv", index_col="station"),
        "distance_matrix": pd.read_csv(proc / "distance_matrix.csv", index_col="station"),
    }
    for feat in CORRELATION_FEATURES:
        inputs[f"correlation_{feat}"] = pd.read_csv(
            proc / f"correlation_{feat}.csv", index_col="station"
        )
    inputs["best_lag"] = pd.read_csv(proc / "best_lag.csv", index_col="station")
    inputs["best_lag_strength"] = pd.read_csv(proc / "best_lag_strength.csv", index_col="station")
    return inputs


def _make_undirected(edges: List[Tuple[str, str]]) -> List[Tuple[str, str]]:
    seen = set()
    undirected = []
    for a, b in edges:
        for src, dst in ((a, b), (b, a)):
            key = (src, dst)
            if key not in seen:
                seen.add(key)
                undirected.append(key)
    return undirected


def _build_graph_variant(
    variant_name: str,
    directed_edges: List[Tuple[str, str]],
    X_tensor: torch.Tensor,
    distance_df: pd.DataFrame,
    mean_abs_corr_df: pd.DataFrame,
    best_lag_df: pd.DataFrame,
    best_lag_strength_df: pd.DataFrame,
    scale_km: float,
    output_dir: Path,
) -> Data:
    station_to_idx = {name: i for i, name in enumerate(STATION_ORDER)}
    all_edges = _make_undirected(directed_edges)

    src = [station_to_idx[a] for a, b in all_edges]
    dst = [station_to_idx[b] for a, b in all_edges]
    weights = []
    edge_rows = []

    for a, b in all_edges:
        dist_km = float(distance_df.loc[a, b])
        mac = float(mean_abs_corr_df.loc[a, b])
        w = edge_weight(dist_km, mac, scale_km)
        weights.append(w)
        edge_rows.append(
            {
                "source_station": a,
                "target_station": b,
                "distance_km": dist_km,
                "mean_abs_corr": mac,
                "edge_weight": w,
                "best_lag_steps": int(best_lag_df.loc[a, b]),
                "best_lag_strength": float(best_lag_strength_df.loc[a, b]),
            }
        )

    edge_index = torch.tensor([src, dst], dtype=torch.long)
    edge_attr = torch.tensor(weights, dtype=torch.float32)

    data = Data(x=X_tensor, edge_index=edge_index, edge_attr=edge_attr)
    data.station_names = STATION_ORDER

    assert edge_index.shape[0] == 2
    assert (edge_index[0] != edge_index[1]).all(), "Self-loops detected"
    assert (edge_attr > 0).all()
    assert edge_attr.shape[0] == edge_index.shape[1]
    node_indices = set(edge_index[0].tolist() + edge_index[1].tolist())
    assert len(node_indices) == len(STATION_ORDER), "Not all stations appear in edges"

    pt_path = output_dir / f"station_graph_{variant_name}.pt"
    torch.save(data, pt_path)
    pd.DataFrame(edge_rows).to_csv(output_dir / f"edge_list_{variant_name}.csv", index=False)
    log.info("Saved graph %s with %d edges", pt_path.name, edge_index.shape[1])
    return data


def build_spatial_graphs(config: Dict[str, Any]) -> Dict[str, Data]:
    base = Path(__file__).resolve().parent.parent
    output_dir = base / config["output_dir"]
    proc_dir = output_dir / "processed"
    proc_dir.mkdir(parents=True, exist_ok=True)

    inputs = load_processed_graph_inputs(config)
    node_features_df = inputs["node_features"].reindex(STATION_ORDER)
    distance_df = inputs["distance_matrix"].reindex(index=STATION_ORDER, columns=STATION_ORDER)

    corr_dfs = [
        inputs[f"correlation_{f}"].reindex(index=STATION_ORDER, columns=STATION_ORDER).fillna(0.0)
        for f in CORRELATION_FEATURES
    ]
    mean_abs_corr = sum(corr_dfs[i].abs() for i in range(len(corr_dfs))) / len(corr_dfs)
    mean_abs_corr_values = mean_abs_corr.to_numpy(copy=True)
    np.fill_diagonal(mean_abs_corr_values, 1.0)
    mean_abs_corr_df = pd.DataFrame(
        mean_abs_corr_values,
        index=mean_abs_corr.index,
        columns=mean_abs_corr.columns,
    )

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(node_features_df.values)
    X_tensor = torch.tensor(X_scaled, dtype=torch.float32)

    scaler_path = proc_dir / "node_feature_scaler.json"
    with open(scaler_path, "w", encoding="utf-8") as f:
        json.dump({"mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist()}, f, indent=2)

    index_map = {name: i for i, name in enumerate(STATION_ORDER)}
    with open(proc_dir / "station_index_map.json", "w", encoding="utf-8") as f:
        json.dump(index_map, f, indent=2)

    k = config.get("k_neighbors", 3)
    scale_km = config.get("scale_km", 200.0)
    best_lag_df = inputs["best_lag"].reindex(index=STATION_ORDER, columns=STATION_ORDER)
    best_lag_strength_df = inputs["best_lag_strength"].reindex(
        index=STATION_ORDER, columns=STATION_ORDER
    )

    dist_edges = build_knn_graph(distance_df, k=k, use_smallest=True)
    corr_edges = build_knn_graph(mean_abs_corr_df, k=k, use_smallest=False)

    graphs = {}
    for variant_name, edges in (
        ("distance_knn", dist_edges),
        ("corr_knn", corr_edges),
    ):
        graphs[variant_name] = _build_graph_variant(
            variant_name,
            edges,
            X_tensor,
            distance_df,
            mean_abs_corr_df,
            best_lag_df,
            best_lag_strength_df,
            scale_km,
            output_dir,
        )

    return graphs
