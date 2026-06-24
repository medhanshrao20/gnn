"""Interactive and static station graph maps."""

import logging
from pathlib import Path
from typing import Any, Dict, List, Tuple

import folium
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

log = logging.getLogger("spatial_gnn")


def plot_station_graph(
    coords_df: pd.DataFrame,
    edges_with_weights: List[Tuple[str, str, float]],
    out_html_path: Path,
    out_png_path: Path = None,
) -> None:
    center = [coords_df["latitude"].mean(), coords_df["longitude"].mean()]
    m = folium.Map(location=center, zoom_start=5)

    for name, row in coords_df.iterrows():
        folium.CircleMarker(
            location=[row.latitude, row.longitude],
            radius=8,
            popup=f"{name}<br>lat: {row.latitude}<br>lon: {row.longitude}",
            color="#2B6CB0",
            fill=True,
            fill_color="#2B6CB0",
        ).add_to(m)

    for src, dst, weight in edges_with_weights:
        folium.PolyLine(
            locations=[
                [coords_df.loc[src, "latitude"], coords_df.loc[src, "longitude"]],
                [coords_df.loc[dst, "latitude"], coords_df.loc[dst, "longitude"]],
            ],
            weight=max(1, weight * 8),
            color="#E53E3E",
            opacity=0.7,
            tooltip=f"{src} -> {dst} | weight: {weight:.3f}",
        ).add_to(m)

    out_html_path.parent.mkdir(parents=True, exist_ok=True)
    m.save(str(out_html_path))

    if out_png_path is not None:
        fig, ax = plt.subplots(figsize=(10, 8))
        ax.scatter(coords_df["longitude"], coords_df["latitude"], c="#2B6CB0", s=80, zorder=3)
        for name, row in coords_df.iterrows():
            ax.annotate(name, (row.longitude, row.latitude), fontsize=7, ha="left")
        for src, dst, weight in edges_with_weights:
            ax.plot(
                [coords_df.loc[src, "longitude"], coords_df.loc[dst, "longitude"]],
                [coords_df.loc[src, "latitude"], coords_df.loc[dst, "latitude"]],
                color="#E53E3E",
                alpha=0.5,
                linewidth=max(0.5, weight * 3),
            )
        ax.set_xlabel("Longitude")
        ax.set_ylabel("Latitude")
        ax.set_title("Station Graph")
        fig.tight_layout()
        fig.savefig(out_png_path, dpi=150)
        plt.close(fig)


def generate_maps(config: Dict[str, Any]) -> None:
    base = Path(__file__).resolve().parent.parent
    output_dir = base / config["output_dir"]
    viz_dir = output_dir / "visualizations"
    viz_dir.mkdir(parents=True, exist_ok=True)

    coords = pd.read_csv(base / config["coords_file"]).set_index("station")

    for variant in ("distance_knn", "corr_knn"):
        edge_path = output_dir / f"edge_list_{variant}.csv"
        if not edge_path.exists():
            log.warning("Edge list not found: %s", edge_path)
            continue
        edges_df = pd.read_csv(edge_path)
        seen = set()
        edges_with_weights = []
        for _, row in edges_df.iterrows():
            key = (row["source_station"], row["target_station"])
            if key in seen:
                continue
            seen.add(key)
            edges_with_weights.append(
                (row["source_station"], row["target_station"], float(row["edge_weight"]))
            )

        plot_station_graph(
            coords,
            edges_with_weights,
            viz_dir / f"station_map_{variant}.html",
            viz_dir / f"station_map_{variant}.png",
        )
        log.info("Saved map for %s", variant)
