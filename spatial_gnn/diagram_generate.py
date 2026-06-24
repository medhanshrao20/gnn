"""Generate spatial GNN station-level graph diagrams in results/visualizations."""

import argparse
import math
from pathlib import Path
from typing import Dict, Iterable, List, Tuple
import yaml

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

from constants import STATION_ORDER


def load_config() -> Dict:
    _ROOT = Path(__file__).resolve().parent
    with open(_ROOT / "config_spatial.yaml", "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_adjacency_from_edges(edge_list_path: Path) -> nx.Graph:
    graph = nx.Graph()
    graph.add_nodes_from(STATION_ORDER)

    if not edge_list_path.exists():
        return graph

    df = pd.read_csv(edge_list_path)
    for _, row in df.iterrows():
        src = row["source_station"]
        dst = row["target_station"]
        w = float(row["edge_weight"])
        # Undirected graph: add or update edge with the average weight if it appears twice
        if graph.has_edge(src, dst):
            existing_w = graph[src][dst]["weight"]
            new_w = (existing_w + w) / 2.0
            graph[src][dst]["weight"] = new_w
            graph[src][dst]["abs_weight"] = abs(new_w)
        else:
            graph.add_edge(
                src,
                dst,
                weight=w,
                abs_weight=abs(w),
                sign="positive" if w >= 0 else "negative",
            )
    return graph


def clean_label(name: str) -> str:
    parts = name.split("_")
    lines: List[str] = []
    current = ""

    for part in parts:
        candidate = part if not current else f"{current}_{part}"
        if len(candidate) <= 18:
            current = candidate
        else:
            if current:
                lines.append(current)
            current = part

    if current:
        lines.append(current)

    return "\n".join(lines)


def fmt(value: float, digits: int = 2) -> str:
    if value is None or not np.isfinite(value):
        return "n/a"
    return f"{value:.{digits}f}"


def layout_graph(graph: nx.Graph) -> Dict[str, Tuple[float, float]]:
    if graph.number_of_nodes() == 1:
        return {next(iter(graph.nodes())): (0.0, 0.0)}

    if graph.number_of_nodes() <= 12 or graph.number_of_edges() == 0:
        return nx.circular_layout(graph)

    return nx.spring_layout(graph, seed=42, k=1.2, iterations=400, weight="abs_weight")


def draw_node_feature_annotations(
    ax: plt.Axes,
    pos: Dict[str, Tuple[float, float]],
    node_stats: Dict[str, Dict[str, float]],
    centralities: Dict[str, Dict[str, float]],
) -> None:
    for node, (x, y) in pos.items():
        stats = node_stats.get(node, {})
        text = (
            f"mean={fmt(stats.get('mean', np.nan))}, std={fmt(stats.get('std', np.nan))}\n"
            f"degree={fmt(centralities.get(node, {}).get('degree', np.nan))}\n"
            f"pagerank={fmt(centralities.get(node, {}).get('pagerank', np.nan))}"
        )

        offset_x = -0.18 if x >= 0 else 0.18
        offset_y = -0.18 if y >= 0 else 0.18
        ax.annotate(
            text,
            xy=(x, y),
            xytext=(x + offset_x, y + offset_y),
            fontsize=8,
            color="#243447",
            ha="right" if x >= 0 else "left",
            va="top" if y >= 0 else "bottom",
            bbox={
                "boxstyle": "round,pad=0.28",
                "facecolor": "white",
                "edgecolor": "#cbd5e0",
                "alpha": 0.92,
            },
            arrowprops={"arrowstyle": "-", "color": "#a0aec0", "lw": 0.8},
        )


def draw_node_feature_panel(
    ax: plt.Axes,
    node_stats: Dict[str, Dict[str, float]],
    centralities: Dict[str, Dict[str, float]],
) -> None:
    rows = []
    for node in STATION_ORDER:
        stats = node_stats.get(node, {})
        rows.append(
            [
                node,
                fmt(stats.get("mean", np.nan)),
                fmt(stats.get("std", np.nan)),
                fmt(centralities.get(node, {}).get("degree", np.nan)),
                fmt(centralities.get(node, {}).get("pagerank", np.nan)),
            ]
        )

    ax.axis("off")
    ax.set_title("Node features", fontsize=12, fontweight="bold", loc="left", pad=8)
    table = ax.table(
        cellText=rows,
        colLabels=["node", "mean", "std", "degree", "pagerank"],
        loc="upper left",
        cellLoc="left",
        colLoc="left",
        colWidths=[0.38, 0.15, 0.15, 0.16, 0.16],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(7.5)
    table.scale(1.0, 1.25)

    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor("#d8dee9")
        if row == 0:
            cell.set_facecolor("#edf2f7")
            cell.set_text_props(fontweight="bold", color="#243447")


def draw_edge_feature_panel(ax: plt.Axes, graph: nx.Graph) -> None:
    rows = []
    for source, target, data in sorted(graph.edges(data=True)):
        rows.append(
            [
                source,
                target,
                fmt(data.get("weight", np.nan), 3),
                fmt(data.get("abs_weight", np.nan), 3),
                data.get("sign", ""),
            ]
        )

    ax.axis("off")
    ax.set_title("Edge features", fontsize=12, fontweight="bold", loc="left", pad=8)

    if not rows:
        ax.text(
            0.0,
            0.92,
            "No connected edges for this graph.\nIsolated nodes are still shown.",
            fontsize=9,
            va="top",
            color="#4a5568",
        )
        return

    table = ax.table(
        cellText=rows,
        colLabels=["source", "target", "weight", "|weight|", "sign"],
        loc="upper left",
        cellLoc="left",
        colLoc="left",
        colWidths=[0.30, 0.30, 0.14, 0.14, 0.12],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(6.5)
    table.scale(1.0, 1.15)

    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor("#d8dee9")
        if row == 0:
            cell.set_facecolor("#edf2f7")
            cell.set_text_props(fontweight="bold", color="#243447")


def save_spatial_graph_diagram(
    variant_name: str,
    edge_list_path: Path,
    node_features_path: Path,
    output_path: Path,
) -> None:
    graph = load_adjacency_from_edges(edge_list_path)

    # Load node stats (using air temperature as a representative feature)
    node_stats = {}
    if node_features_path.exists():
        df = pd.read_csv(node_features_path, index_col="station")
        for station in STATION_ORDER:
            if station in df.index:
                node_stats[station] = {
                    "mean": float(df.loc[station, "air_temperature_mean"]),
                    "std": float(df.loc[station, "air_temperature_std"]),
                }
    else:
        node_stats = {station: {"mean": np.nan, "std": np.nan} for station in STATION_ORDER}

    # Compute networkx centralities
    deg_cent = nx.degree_centrality(graph)
    pagerank = nx.pagerank(graph, weight="weight") if graph.number_of_edges() > 0 else {}

    centralities = {
        station: {
            "degree": deg_cent.get(station, 0.0),
            "pagerank": pagerank.get(station, 1.0 / len(STATION_ORDER)),
        }
        for station in STATION_ORDER
    }

    fig = plt.figure(figsize=(18, 11), constrained_layout=True)
    spec = fig.add_gridspec(nrows=2, ncols=2, width_ratios=[2.05, 1.35], height_ratios=[1.0, 1.0])
    graph_ax = fig.add_subplot(spec[:, 0])
    node_ax = fig.add_subplot(spec[0, 1])
    edge_ax = fig.add_subplot(spec[1, 1])

    pos = layout_graph(graph)
    isolated = set(nx.isolates(graph))
    connected_nodes = [node for node in graph.nodes if node not in isolated]

    nx.draw_networkx_nodes(
        graph,
        pos,
        nodelist=connected_nodes,
        node_color="#3498db",
        edgecolors="#1f618d",
        linewidths=1.6,
        node_size=2400,
        alpha=0.92,
        ax=graph_ax,
    )
    nx.draw_networkx_nodes(
        graph,
        pos,
        nodelist=list(isolated),
        node_color="#edf2f7",
        edgecolors="#718096",
        linewidths=1.8,
        node_size=2400,
        alpha=1.0,
        ax=graph_ax,
    )

    edges = list(graph.edges(data=True))
    if edges:
        max_weight = max(data["abs_weight"] for _, _, data in edges) or 1.0
        widths = [1.4 + 5.2 * (data["abs_weight"] / max_weight) for _, _, data in edges]
        edge_colors = ["#2b6cb0" if data["weight"] >= 0 else "#c53030" for _, _, data in edges]

        edge_draw_kwargs = {
            "width": widths,
            "edge_color": edge_colors,
            "alpha": 0.70,
            "arrows": isinstance(graph, nx.DiGraph),
            "ax": graph_ax,
        }

        nx.draw_networkx_edges(graph, pos, **edge_draw_kwargs)
        edge_labels = {(source, target): f"w={data['weight']:.2f}" for source, target, data in edges}
        nx.draw_networkx_edge_labels(
            graph,
            pos,
            edge_labels=edge_labels,
            font_size=8,
            font_color="#1a202c",
            bbox={"boxstyle": "round,pad=0.2", "facecolor": "white", "edgecolor": "none", "alpha": 0.82},
            ax=graph_ax,
        )

    labels = {node: clean_label(node) for node in graph.nodes}
    nx.draw_networkx_labels(
        graph,
        pos,
        labels=labels,
        font_size=8.0,
        font_weight="bold",
        font_color="#1a202c",
        ax=graph_ax,
    )
    draw_node_feature_annotations(graph_ax, pos, node_stats, centralities)

    graph_ax.set_title(
        f"Spatial Graph - {variant_name}\nall {graph.number_of_nodes()} stations kept, {graph.number_of_edges()} edges shown",
        fontsize=16,
        fontweight="bold",
        pad=16,
    )
    graph_ax.text(
        0.01,
        0.01,
        "Blue edges = positive weight, red edges = negative weight. Gray nodes are isolated in this graph.",
        transform=graph_ax.transAxes,
        fontsize=9,
        color="#4a5568",
        va="bottom",
    )
    graph_ax.axis("off")
    graph_ax.set_aspect("equal")
    graph_ax.margins(0.28)

    draw_node_feature_panel(node_ax, node_stats, centralities)
    draw_edge_feature_panel(edge_ax, graph)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate spatial station-level graph diagrams in results/visualizations/"
    )
    parser.add_argument(
        "--variants",
        nargs="+",
        default=["distance_knn", "corr_knn"],
        help="Spatial graph variants to render.",
    )
    args = parser.parse_args()

    config = load_config()
    _ROOT = Path(__file__).resolve().parent
    output_dir = (_ROOT / config["output_dir"]).resolve()
    node_features_path = output_dir / "processed" / "node_features.csv"
    vis_dir = output_dir / "visualizations"

    for variant in args.variants:
        edge_list_path = output_dir / f"edge_list_{variant}.csv"
        if not edge_list_path.exists():
            print(f"Warning: Edge list path not found: {edge_list_path}")
            continue

        output_path = vis_dir / f"spatial_graph_{variant}_diagram.png"
        print(f"Generating diagram for spatial graph: {variant}...")
        save_spatial_graph_diagram(variant, edge_list_path, node_features_path, output_path)
        print(f"Saved diagram to: {output_path}")


if __name__ == "__main__":
    main()
