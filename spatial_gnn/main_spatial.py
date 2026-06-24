"""Spatial GNN pipeline orchestrator."""

import argparse
import logging
import sys
from pathlib import Path

# Ensure spatial_gnn package root is on sys.path
_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from analysis.clustering import run_clustering
from analysis.comparison import run_comparison
from analysis.lag_analysis import run_lag_analysis
from gnn.embeddings import compute_projections
from gnn.trainer import train_all_models
from graph.spatial_graph import build_spatial_graphs
from preprocessing.correlation import build_correlation_matrices
from preprocessing.distance import build_distance_matrix
from preprocessing.features import build_node_features
from reports.generator import generate_reports
from utils import (
    load_all_station_data,
    load_config,
    run_stage,
    save_run_metadata,
    set_seed,
    setup_logging,
)
from visualization.embedding_plot import generate_embedding_plots
from visualization.heatmaps import generate_heatmaps
from visualization.map_plot import generate_maps

log = logging.getLogger("spatial_gnn")


def parse_args():
    parser = argparse.ArgumentParser(description="Spatial GNN pipeline for offshore stations")
    parser.add_argument(
        "--config",
        default="config_spatial.yaml",
        help="Path to config YAML (relative to spatial_gnn/)",
    )
    parser.add_argument("--skip_gnn", action="store_true", help="Skip GNN training and downstream analysis")
    parser.add_argument("--seed", type=int, default=None, help="Override random seed")
    parser.add_argument("--log_level", default=None, help="Override log level")
    return parser.parse_args()


def main():
    args = parse_args()
    config = load_config(args.config)

    if args.seed is not None:
        config["random_seed"] = args.seed
    if args.log_level is not None:
        config["log_level"] = args.log_level

    setup_logging(config["log_level"], config["output_dir"])
    set_seed(config["random_seed"])
    save_run_metadata(config, args)

    output_dir = _ROOT / config["output_dir"]
    for subdir in (
        "processed",
        "checkpoints",
        "embeddings",
        "loss_curves",
        "projections",
        "analysis",
        "visualizations",
        "reports",
    ):
        (output_dir / subdir).mkdir(parents=True, exist_ok=True)

    station_dfs = load_all_station_data(config)

    run_stage("Node Features", build_node_features, station_dfs, config, config=config)
    run_stage("Distance Matrix", build_distance_matrix, config, config=config)
    run_stage("Correlation Matrices", build_correlation_matrices, station_dfs, config, config=config)
    run_stage("Graph Construction", build_spatial_graphs, config, config=config)

    if not args.skip_gnn:
        run_stage("GNN Training", train_all_models, config, config=config)
        run_stage("Embedding Projections", compute_projections, config, config=config)
        run_stage("Clustering", run_clustering, config, config=config)
        run_stage("Lag Analysis", run_lag_analysis, station_dfs, config, config=config)
        run_stage("Embedding Comparison", run_comparison, config, config=config)

    run_stage("Map Plots", generate_maps, config, config=config)
    run_stage("Heatmaps", generate_heatmaps, config, config=config)
    if not args.skip_gnn:
        run_stage("Embedding Plots", generate_embedding_plots, config, config=config)

    run_stage("Report Generation", generate_reports, config, config=config)

    log.info("Spatial GNN pipeline complete.")


if __name__ == "__main__":
    main()
