"""Spatial GNN summary report generation."""

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from constants import CORRELATION_FEATURES, STATION_ORDER
from utils import config_hash

log = logging.getLogger("spatial_gnn")


def _top_correlated_pairs(corr_df: pd.DataFrame, n: int = 5) -> List[Dict]:
    pairs = []
    stations = corr_df.index.tolist()
    for i, a in enumerate(stations):
        for j, b in enumerate(stations):
            if i >= j:
                continue
            pairs.append({"station_a": a, "station_b": b, "correlation": float(corr_df.loc[a, b])})
    pairs.sort(key=lambda x: abs(x["correlation"]), reverse=True)
    return pairs[:n]


def _top_lag_pairs(lag_df: pd.DataFrame, strength_df: pd.DataFrame, n: int = 5) -> List[Dict]:
    pairs = []
    for a in STATION_ORDER:
        for b in STATION_ORDER:
            if a == b:
                continue
            pairs.append(
                {
                    "source": a,
                    "target": b,
                    "lag": int(lag_df.loc[a, b]),
                    "strength": float(strength_df.loc[a, b]),
                }
            )
    pairs.sort(key=lambda x: abs(x["strength"]), reverse=True)
    return pairs[:n]


def _dataframe_to_markdown(df: pd.DataFrame) -> str:
    try:
        return df.to_markdown(index=False)
    except ImportError:
        return df.to_string(index=False)


def generate_reports(config: Dict[str, Any]) -> Dict[str, Any]:
    base = Path(__file__).resolve().parent.parent
    output_dir = base / config["output_dir"]
    proc_dir = output_dir / "processed"
    reports_dir = output_dir / "reports"
    viz_dir = output_dir / "visualizations"
    reports_dir.mkdir(parents=True, exist_ok=True)

    coords = pd.read_csv(base / config["coords_file"])
    node_features = pd.read_csv(proc_dir / "node_features.csv", index_col="station")
    dist = pd.read_csv(proc_dir / "distance_matrix.csv", index_col="station")

    off_diag = dist.values[~np.eye(len(STATION_ORDER), dtype=bool)]
    nearest = dist.where(~np.eye(len(STATION_ORDER), dtype=bool)).stack().idxmin()
    farthest = dist.where(~np.eye(len(STATION_ORDER), dtype=bool)).stack().idxmax()

    corr_summaries = {}
    for feat in CORRELATION_FEATURES:
        corr = pd.read_csv(proc_dir / f"correlation_{feat}.csv", index_col="station")
        corr_summaries[feat] = _top_correlated_pairs(corr)

    best_lag = pd.read_csv(proc_dir / "best_lag.csv", index_col="station")
    best_lag_strength = pd.read_csv(proc_dir / "best_lag_strength.csv", index_col="station")
    top_lags = _top_lag_pairs(best_lag, best_lag_strength)

    lag_check_path = output_dir / "analysis" / "lag_bearing_check.csv"
    credible_count = 0
    if lag_check_path.exists():
        credible_count = int(pd.read_csv(lag_check_path)["physically_credible"].sum())

    graph_summary = {}
    for variant in ("distance_knn", "corr_knn"):
        edge_path = output_dir / f"edge_list_{variant}.csv"
        if edge_path.exists():
            edges = pd.read_csv(edge_path)
            n_edges = len(edges)
            density = n_edges / (len(STATION_ORDER) * (len(STATION_ORDER) - 1))
            graph_summary[variant] = {"edge_count": n_edges, "density": density}

    gnn_results = []
    gnn_report = reports_dir / "gnn_training_report.json"
    if gnn_report.exists():
        with open(gnn_report, encoding="utf-8") as f:
            gnn_results = json.load(f)

    clustering_summary = {}
    cluster_json = output_dir / "analysis" / "clustering_summary.json"
    if cluster_json.exists():
        with open(cluster_json, encoding="utf-8") as f:
            clustering_summary = json.load(f)

    png_files = sorted(str(p.relative_to(output_dir)) for p in viz_dir.glob("*.png"))
    html_files = sorted(str(p.relative_to(output_dir)) for p in viz_dir.glob("*.html"))

    summary = {
        "timestamp": datetime.now().isoformat(),
        "random_seed": config.get("random_seed"),
        "config_hash": config_hash(config),
        "station_count": len(STATION_ORDER),
        "node_feature_shape": list(node_features.shape),
        "node_feature_column_stats": {
            col: {"mean": float(node_features[col].mean()), "std": float(node_features[col].std())}
            for col in node_features.columns
        },
        "distance_summary": {
            "min_km": float(off_diag.min()),
            "max_km": float(off_diag.max()),
            "mean_km": float(off_diag.mean()),
            "nearest_pair": {"stations": list(nearest), "km": float(dist.loc[nearest[0], nearest[1]])},
            "farthest_pair": {"stations": list(farthest), "km": float(dist.loc[farthest[0], farthest[1]])},
        },
        "correlation_top_pairs": corr_summaries,
        "top_lag_pairs": top_lags,
        "physically_credible_lag_count": credible_count,
        "graph_summary": graph_summary,
        "gnn_training": gnn_results,
        "clustering": clustering_summary,
        "output_files": {"png": png_files, "html": html_files},
        "key_findings": (
            f"Built spatial graph over {len(STATION_ORDER)} North Sea / Norwegian Sea platforms. "
            f"Mean inter-station distance {off_diag.mean():.1f} km. "
            f"{credible_count} station pairs show lag patterns aligned with prevailing wind direction."
        ),
    }

    with open(reports_dir / "spatial_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    md_lines = [
        "# Spatial GNN Summary Report",
        "",
        f"**Generated:** {summary['timestamp']}",
        f"**Random seed:** {summary['random_seed']}",
        f"**Config hash:** {summary['config_hash']}",
        "",
        "## Station Inventory",
        "",
        _dataframe_to_markdown(coords),
        "",
        "## Node Feature Matrix",
        "",
        f"Shape: {node_features.shape[0]} stations x {node_features.shape[1]} features",
        "",
        "## Distance Matrix Summary",
        "",
        f"- Min distance: {summary['distance_summary']['min_km']:.1f} km",
        f"- Max distance: {summary['distance_summary']['max_km']:.1f} km",
        f"- Mean distance: {summary['distance_summary']['mean_km']:.1f} km",
        f"- Nearest pair: {nearest[0]} <-> {nearest[1]} ({summary['distance_summary']['nearest_pair']['km']:.1f} km)",
        f"- Farthest pair: {farthest[0]} <-> {farthest[1]} ({summary['distance_summary']['farthest_pair']['km']:.1f} km)",
        "",
        "## Correlation Summary",
        "",
    ]

    for feat, pairs in corr_summaries.items():
        md_lines.append(f"### {feat}")
        for p in pairs:
            md_lines.append(f"- {p['station_a']} <-> {p['station_b']}: r={p['correlation']:.3f}")
        md_lines.append("")

    md_lines.extend(
        [
            "## Top Lag Pairs",
            "",
        ]
    )
    for p in top_lags:
        md_lines.append(f"- {p['source']} -> {p['target']}: lag={p['lag']}, r={p['strength']:.3f}")

    md_lines.extend(
        [
            "",
            f"**Physically credible lags:** {credible_count}",
            "",
            "## Graph Construction",
            "",
        ]
    )
    for variant, info in graph_summary.items():
        md_lines.append(f"- {variant}: {info['edge_count']} edges, density={info['density']:.4f}")

    md_lines.extend(["", "## GNN Training Results", ""])
    for run in gnn_results:
        md_lines.append(
            f"- **{run['run_name']}**: loss={run.get('final_loss')}, status={run.get('status')}"
        )

    md_lines.extend(["", "## Key Findings", "", summary["key_findings"], "", "## Output File Index", ""])
    for f in png_files + html_files:
        md_lines.append(f"- `{f}`")

    with open(reports_dir / "spatial_summary.md", "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines))

    log.info("Saved spatial summary reports")
    return summary
