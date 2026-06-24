"""2D embedding projections and metrics."""

import logging
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

log = logging.getLogger("spatial_gnn")


def _pairwise_dist_stats(embeddings: np.ndarray) -> Dict[str, float]:
    from scipy.spatial.distance import pdist

    dists = pdist(embeddings, metric="euclidean")
    return {"mean_pairwise_dist": float(dists.mean()), "std_pairwise_dist": float(dists.std())}


def _embedding_metrics(embeddings: np.ndarray) -> Dict[str, float]:
    stats = _pairwise_dist_stats(embeddings)
    stats["avg_embedding_variance"] = float(embeddings.var(axis=0).mean())
    stats["sparsity"] = float((np.abs(embeddings) < 1e-3).mean())
    return stats


def compute_projections(config: Dict[str, Any]) -> pd.DataFrame:
    base = Path(__file__).resolve().parent.parent
    output_dir = base / config["output_dir"]
    emb_dir = output_dir / "embeddings"
    proj_dir = output_dir / "projections"
    analysis_dir = output_dir / "analysis"
    proj_dir.mkdir(parents=True, exist_ok=True)
    analysis_dir.mkdir(parents=True, exist_ok=True)

    all_metrics = []
    for emb_path in sorted(emb_dir.glob("*_embeddings.csv")):
        run_name = emb_path.stem.replace("_embeddings", "")
        emb_df = pd.read_csv(emb_path, index_col="station")
        embeddings = emb_df.values

        metrics = _embedding_metrics(embeddings)
        metrics["run_name"] = run_name
        all_metrics.append(metrics)

        pca = PCA(n_components=2, random_state=42)
        coords_pca = pca.fit_transform(embeddings)

        try:
            tsne = TSNE(n_components=2, perplexity=4, max_iter=1000, random_state=42)
        except TypeError:
            tsne = TSNE(n_components=2, perplexity=4, n_iter=1000, random_state=42)
        coords_tsne = tsne.fit_transform(embeddings)

        try:
            import umap

            reducer = umap.UMAP(n_neighbors=4, min_dist=0.1, random_state=42)
            coords_umap = reducer.fit_transform(embeddings)
        except ImportError:
            coords_umap = coords_tsne

        for proj_type, coords in (
            ("pca", coords_pca),
            ("tsne", coords_tsne),
            ("umap", coords_umap),
        ):
            out_df = pd.DataFrame(
                {"station": emb_df.index, "x": coords[:, 0], "y": coords[:, 1]}
            )
            out_df.to_csv(proj_dir / f"{run_name}_{proj_type}_2d.csv", index=False)

    metrics_df = pd.DataFrame(all_metrics)
    metrics_df.to_csv(analysis_dir / "embedding_metrics.csv", index=False)
    log.info("Saved embedding projections and metrics")
    return metrics_df
