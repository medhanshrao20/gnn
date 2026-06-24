"""Tests for spatial graph construction."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from graph.spatial_graph import build_knn_graph, data_to_adj
from torch_geometric.data import Data


def test_build_knn_graph_edge_count():
    stations = ["A", "B", "C", "D", "E"]
    rng = np.random.default_rng(0)
    mat_values = rng.random((5, 5))
    np.fill_diagonal(mat_values, 0)
    mat = pd.DataFrame(mat_values, index=stations, columns=stations)
    edges = build_knn_graph(mat, k=3, use_smallest=True)
    assert len(edges) == 5 * 3
    assert all(a != b for a, b in edges)


def test_data_object_shapes():
    x = torch.randn(13, 12)
    src = torch.randint(0, 13, (20,))
    dst = torch.randint(0, 13, (20,))
    mask = src != dst
    src, dst = src[mask], dst[mask]
    edge_attr = torch.rand(len(src))
    data = Data(x=x, edge_index=torch.stack([src, dst]), edge_attr=edge_attr)
    assert data.x.shape == (13, 12)
    assert data.edge_index.shape[0] == 2
    assert data.edge_attr.shape[0] == data.edge_index.shape[1]
    A = data_to_adj(data, n_nodes=13)
    assert A.shape == (13, 13)
