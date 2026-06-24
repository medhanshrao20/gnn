"""Compare embedding runs and graph variants."""

import json
import logging
from pathlib import Path
from typing import Any, Dict

import pandas as pd
from scipy.spatial.distance import pdist, squareform

log = logging.getLogger("spatial_gnn")


def run_comparison(config: Dict[str, Any]) -> Dict[str, Any]:
    base = Path(__file__).resolve().parent.parent
    output_dir = base / config["output_dir"]
    analysis_dir = output_dir / "analysis"
    analysis_dir.mkdir(parents=True, exist_ok=True)

    emb_dir = output_dir / "embeddings"
    emb_files = sorted(emb_dir.glob("*_embeddings.csv"))
    if len(emb_files) < 2:
        log.warning("Not enough embedding files for comparison")
        return {}

    names = []
    vectors = []
    for path in emb_files:
        run_name = path.stem.replace("_embeddings", "")
        df = pd.read_csv(path, index_col="station")
        names.append(run_name)
        vectors.append(df.values.flatten())

    comparison_rows = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a = pd.read_csv(emb_files[i], index_col="station")
            b = pd.read_csv(emb_files[j], index_col="station")
            common = a.index.intersection(b.index)
            diff = (a.loc[common].values - b.loc[common].values) ** 2
            comparison_rows.append(
                {
                    "run_a": names[i],
                    "run_b": names[j],
                    "mse": float(diff.mean()),
                    "max_abs_diff": float(abs(a.loc[common].values - b.loc[common].values).max()),
                }
            )

    comparison_df = pd.DataFrame(comparison_rows)
    comparison_df.to_csv(analysis_dir / "embedding_comparison.csv", index=False)

    summary = {
        "num_runs": len(names),
        "run_names": names,
        "pairwise_comparisons": comparison_rows,
    }
    with open(analysis_dir / "embedding_comparison_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    log.info("Saved embedding comparison results")
    return summary
