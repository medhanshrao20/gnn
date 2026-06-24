"""Heatmap visualizations for spatial GNN matrices."""

import logging
from pathlib import Path
from typing import Any, Dict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from constants import CORRELATION_FEATURES

log = logging.getLogger("spatial_gnn")


def _plot_matrix(df: pd.DataFrame, title: str, out_path: Path, **kwargs) -> None:
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(df, annot=True, ax=ax, **kwargs)
    ax.set_title(title)
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def generate_heatmaps(config: Dict[str, Any]) -> None:
    base = Path(__file__).resolve().parent.parent
    output_dir = base / config["output_dir"]
    proc_dir = output_dir / "processed"
    viz_dir = output_dir / "visualizations"
    viz_dir.mkdir(parents=True, exist_ok=True)

    dist = pd.read_csv(proc_dir / "distance_matrix.csv", index_col="station")
    _plot_matrix(dist, "Distance Matrix (km)", viz_dir / "heatmap_distance_matrix.png", cmap="YlOrRd", fmt=".0f")

    for feat in CORRELATION_FEATURES:
        corr = pd.read_csv(proc_dir / f"correlation_{feat}.csv", index_col="station")
        _plot_matrix(
            corr,
            f"Correlation: {feat}",
            viz_dir / f"heatmap_correlation_{feat}.png",
            cmap="RdBu_r",
            vmin=-1,
            vmax=1,
            fmt=".2f",
        )

    best_lag = pd.read_csv(proc_dir / "best_lag.csv", index_col="station")
    _plot_matrix(
        best_lag,
        "Best Lag (steps)",
        viz_dir / "heatmap_best_lag.png",
        cmap="coolwarm",
        center=0,
        fmt=".0f",
    )

    best_lag_strength = pd.read_csv(proc_dir / "best_lag_strength.csv", index_col="station")
    _plot_matrix(
        best_lag_strength,
        "Best Lag Strength",
        viz_dir / "heatmap_best_lag_strength.png",
        cmap="RdBu_r",
        vmin=-1,
        vmax=1,
        fmt=".2f",
    )

    node_features = pd.read_csv(proc_dir / "node_features.csv", index_col="station")
    from sklearn.preprocessing import StandardScaler

    scaled = StandardScaler().fit_transform(node_features.values)
    scaled_df = pd.DataFrame(scaled, index=node_features.index, columns=node_features.columns)
    _plot_matrix(
        scaled_df,
        "Node Features (standardized)",
        viz_dir / "heatmap_node_features.png",
        cmap="viridis",
        fmt=".2f",
    )

    for variant in ("distance_knn", "corr_knn"):
        edge_path = output_dir / f"edge_list_{variant}.csv"
        if not edge_path.exists():
            continue
        edges = pd.read_csv(edge_path)
        stations = dist.index.tolist()
        weight_mat = pd.DataFrame(0.0, index=stations, columns=stations)
        for _, row in edges.iterrows():
            weight_mat.loc[row["source_station"], row["target_station"]] = row["edge_weight"]
        _plot_matrix(
            weight_mat,
            f"Edge Weights ({variant})",
            viz_dir / f"heatmap_edge_weights_{variant}.png",
            cmap="YlOrRd",
            fmt=".3f",
        )

    log.info("Saved heatmaps to %s", viz_dir)
