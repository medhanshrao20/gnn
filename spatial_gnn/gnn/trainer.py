"""GNN training for spatial station graphs."""

import json
import logging
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from graph.spatial_graph import data_to_adj
from gnn.models import GraphSAGEStationModel, GATStationModel

log = logging.getLogger("spatial_gnn")


def train_one_run(
    data,
    model: torch.nn.Module,
    config: Dict[str, Any],
    run_name: str,
    output_dir: Path,
) -> Tuple[Optional[torch.Tensor], str]:
    A = data_to_adj(data, n_nodes=data.x.shape[0])
    X = data.x

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config["gnn_lr"],
        weight_decay=config["weight_decay"],
    )

    best_loss = float("inf")
    best_embeddings = None
    loss_history = []

    ckpt_dir = output_dir / "checkpoints"
    emb_dir = output_dir / "embeddings"
    loss_dir = output_dir / "loss_curves"
    for d in (ckpt_dir, emb_dir, loss_dir):
        d.mkdir(parents=True, exist_ok=True)

    for epoch in range(config["gnn_epochs"]):
        model.train()
        optimizer.zero_grad()
        x_hat, z = model(X, A)
        loss = F.mse_loss(x_hat, X)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), config["gradient_clip_norm"])
        optimizer.step()

        loss_val = loss.item()
        loss_history.append({"epoch": epoch, "loss": loss_val})

        if np.isnan(loss_val) or np.isinf(loss_val):
            log.critical("%s: NaN/Inf loss at epoch %d. Marking FAILED.", run_name, epoch)
            return None, "FAILED"

        if loss_val < best_loss:
            best_loss = loss_val
            best_embeddings = z.detach().clone()
            torch.save(model.state_dict(), ckpt_dir / f"{run_name}_best.pt")

        if epoch % 50 == 0:
            log.info("%s epoch %d: loss=%.6f", run_name, epoch, loss_val)

    if best_embeddings is None:
        return None, "FAILED"

    if best_embeddings.std() < 0.01:
        log.warning("%s: embeddings collapsed (std < 0.01)", run_name)
        status = "COLLAPSED"
    else:
        status = "STABLE"

    station_names = getattr(data, "station_names", list(range(data.x.shape[0])))
    emb_df = pd.DataFrame(
        best_embeddings.numpy(),
        index=station_names,
        columns=[f"dim_{i}" for i in range(best_embeddings.shape[1])],
    )
    emb_df.index.name = "station"
    emb_df.to_csv(emb_dir / f"{run_name}_embeddings.csv")
    pd.DataFrame(loss_history).to_csv(loss_dir / f"{run_name}_loss.csv", index=False)

    return best_embeddings, status


def train_all_models(config: Dict[str, Any]) -> Dict[str, Any]:
    base = Path(__file__).resolve().parent.parent
    output_dir = base / config["output_dir"]
    report_dir = output_dir / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)

    in_features = 12
    hidden_dim = config["hidden_dim"]
    embedding_dim = config["embedding_dim"]
    dropout = config.get("dropout", 0.1)

    runs = []
    if config.get("train_graphsage", True):
        runs.extend(
            [
                ("GraphSAGE_distance_knn", "distance_knn", GraphSAGEStationModel),
                ("GraphSAGE_corr_knn", "corr_knn", GraphSAGEStationModel),
            ]
        )
    if config.get("train_gat", True):
        runs.extend(
            [
                ("GAT_distance_knn", "distance_knn", GATStationModel),
                ("GAT_corr_knn", "corr_knn", GATStationModel),
            ]
        )

    results = []
    for run_name, graph_variant, model_cls in runs:
        pt_path = output_dir / f"station_graph_{graph_variant}.pt"
        if not pt_path.exists():
            log.error("Graph file missing: %s", pt_path)
            continue
        data = torch.load(pt_path, weights_only=False)

        if model_cls is GATStationModel:
            model = model_cls(
                in_features,
                hidden_dim,
                embedding_dim,
                num_heads=config.get("gat_num_heads", 4),
                dropout=dropout,
            )
        else:
            model = model_cls(in_features, hidden_dim, embedding_dim, dropout=dropout)

        embeddings, status = train_one_run(data, model, config, run_name, output_dir)
        final_loss = None
        loss_csv = output_dir / "loss_curves" / f"{run_name}_loss.csv"
        if loss_csv.exists():
            final_loss = float(pd.read_csv(loss_csv)["loss"].iloc[-1])

        emb_shape = list(embeddings.shape) if embeddings is not None else None
        results.append(
            {
                "run_name": run_name,
                "graph_variant": graph_variant,
                "final_loss": final_loss,
                "status": status,
                "embedding_shape": emb_shape,
            }
        )

    report_path = report_dir / "gnn_training_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    log.info("Saved GNN training report to %s", report_path)
    return {"runs": results}
