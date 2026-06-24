"""Tests for GNN models."""

import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from gnn.models import GraphSAGEStationModel, GATStationModel


def _mock_adj(n):
    A = torch.rand(n, n)
    A.fill_diagonal_(0)
    return A


def test_graphsage_forward_shape():
    n, in_f, emb = 5, 4, 8
    model = GraphSAGEStationModel(in_f, 16, emb)
    X = torch.randn(n, in_f)
    A = _mock_adj(n)
    x_hat, z = model(X, A)
    assert z.shape == (n, emb)
    assert x_hat.shape == (n, in_f)


def test_gat_no_nan():
    n, in_f, emb = 5, 4, 8
    model = GATStationModel(in_f, 16, emb, num_heads=4)
    X = torch.randn(n, in_f)
    A = _mock_adj(n)
    x_hat, z = model(X, A)
    assert not torch.isnan(z).any()
    assert not torch.isnan(x_hat).any()


def test_graphsage_loss_decreases():
    n, in_f = 5, 4
    model = GraphSAGEStationModel(in_f, 16, 8)
    X = torch.randn(n, in_f)
    A = _mock_adj(n)
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    losses = []
    for _ in range(10):
        opt.zero_grad()
        x_hat, _ = model(X, A)
        loss = F.mse_loss(x_hat, X)
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert losses[-1] < losses[0]
