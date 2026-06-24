"""Clustering analysis on station embeddings."""

import json
import logging
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score

from constants import STATION_ORDER

log = logging.getLogger("spatial_gnn")


def run_clustering(config: Dict[str, Any]) -> Dict[str, Any]:
    base = Path(__file__).resolve().parent.parent
    output_dir = base / config["output_dir"]
    proc_dir = output_dir / "processed"
    analysis_dir = output_dir / "analysis"
    analysis_dir.mkdir(parents=True, exist_ok=True)

    node_features = pd.read_csv(proc_dir / "node_features.csv", index_col="station")
    coords = pd.read_csv(base / config["coords_file"]).set_index("station").reindex(STATION_ORDER)
    geo_features = coords[["latitude", "longitude"]].values

    k_values = config.get("cluster_k_values", [2, 3, 4])
    assignment_rows: List[Dict] = []
    summary: List[Dict] = []

    emb_files = sorted((output_dir / "embeddings").glob("*_embeddings.csv"))
    for emb_path in emb_files:
        run_name = emb_path.stem.replace("_embeddings", "")
        emb_df = pd.read_csv(emb_path, index_col="station")
        X_emb = emb_df.values

        for k in k_values:
            km_emb = KMeans(n_clusters=k, random_state=config.get("random_seed", 42), n_init=10)
            emb_labels = km_emb.fit_predict(X_emb)

            hc = AgglomerativeClustering(n_clusters=k, linkage="ward")
            hc_labels = hc.fit_predict(X_emb)

            km_feat = KMeans(n_clusters=k, random_state=config.get("random_seed", 42), n_init=10)
            feat_labels = km_feat.fit_predict(node_features.values)

            km_geo = KMeans(n_clusters=k, random_state=config.get("random_seed", 42), n_init=10)
            geo_labels = km_geo.fit_predict(geo_features)

            ari_feat = adjusted_rand_score(emb_labels, feat_labels)
            ari_geo = adjusted_rand_score(emb_labels, geo_labels)
            sil_emb = silhouette_score(X_emb, emb_labels) if k > 1 and len(set(emb_labels)) > 1 else float("nan")
            sil_feat = (
                silhouette_score(node_features.values, feat_labels)
                if k > 1 and len(set(feat_labels)) > 1
                else float("nan")
            )
            sil_geo = (
                silhouette_score(geo_features, geo_labels)
                if k > 1 and len(set(geo_labels)) > 1
                else float("nan")
            )

            summary.append(
                {
                    "run_name": run_name,
                    "k": k,
                    "method": "kmeans_embedding",
                    "silhouette": sil_emb,
                    "ari_vs_features": ari_feat,
                    "ari_vs_geographic": ari_geo,
                }
            )
            summary.append(
                {
                    "run_name": run_name,
                    "k": k,
                    "method": "hierarchical_embedding",
                    "silhouette": silhouette_score(X_emb, hc_labels)
                    if k > 1 and len(set(hc_labels)) > 1
                    else float("nan"),
                    "ari_vs_features": adjusted_rand_score(hc_labels, feat_labels),
                    "ari_vs_geographic": adjusted_rand_score(hc_labels, geo_labels),
                }
            )
            summary.append(
                {
                    "run_name": run_name,
                    "k": k,
                    "method": "kmeans_features_baseline",
                    "silhouette": sil_feat,
                    "ari_vs_features": 1.0,
                    "ari_vs_geographic": adjusted_rand_score(feat_labels, geo_labels),
                }
            )
            summary.append(
                {
                    "run_name": run_name,
                    "k": k,
                    "method": "kmeans_geographic_baseline",
                    "silhouette": sil_geo,
                    "ari_vs_features": adjusted_rand_score(geo_labels, feat_labels),
                    "ari_vs_geographic": 1.0,
                }
            )

            for station, label in zip(emb_df.index, emb_labels):
                assignment_rows.append(
                    {
                        "run_name": run_name,
                        "k": k,
                        "method": "kmeans_embedding",
                        "station": station,
                        "cluster": int(label),
                    }
                )
            for station, label in zip(emb_df.index, hc_labels):
                assignment_rows.append(
                    {
                        "run_name": run_name,
                        "k": k,
                        "method": "hierarchical_embedding",
                        "station": station,
                        "cluster": int(label),
                    }
                )

    pd.DataFrame(assignment_rows).to_csv(analysis_dir / "cluster_assignments.csv", index=False)
    with open(analysis_dir / "clustering_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    log.info("Saved clustering results")
    return {"summary": summary}
