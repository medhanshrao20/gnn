"""2D embedding scatter plots."""

import logging
from pathlib import Path
from typing import Any, Dict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

log = logging.getLogger("spatial_gnn")

NORWEGIAN_SEA = {"NORNE", "HEIDRUN", "VISUNDFELTET"}


def _sea_area_color(station: str) -> str:
    return "#E53E3E" if station in NORWEGIAN_SEA else "#2B6CB0"


def generate_embedding_plots(config: Dict[str, Any]) -> None:
    base = Path(__file__).resolve().parent.parent
    output_dir = base / config["output_dir"]
    proj_dir = output_dir / "projections"
    viz_dir = output_dir / "visualizations"
    viz_dir.mkdir(parents=True, exist_ok=True)

    for proj_path in sorted(proj_dir.glob("*_*_2d.csv")):
        stem = proj_path.stem
        if stem.endswith("_2d"):
            stem = stem[:-3]
        run_name, proj_type = stem.rsplit("_", 1)
        df = pd.read_csv(proj_path)

        fig, ax = plt.subplots(figsize=(10, 8))
        for _, row in df.iterrows():
            color = _sea_area_color(row["station"])
            ax.scatter(row["x"], row["y"], c=color, s=100, zorder=3)
            ax.annotate(row["station"], (row["x"], row["y"]), fontsize=8, ha="left")

        ax.set_xlabel(f"{proj_type.upper()} 1")
        ax.set_ylabel(f"{proj_type.upper()} 2")
        ax.set_title(f"{run_name} - {proj_type.upper()} projection")
        fig.tight_layout()
        out_path = viz_dir / f"embedding_{run_name}_{proj_type}.png"
        fig.savefig(out_path, dpi=150)
        plt.close(fig)

    log.info("Saved embedding plots")
