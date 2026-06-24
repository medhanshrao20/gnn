"""Pure PyTorch GNN models for station-level graphs."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class GraphSAGEStationModel(nn.Module):
    def __init__(self, in_features: int, hidden_dim: int, embedding_dim: int, dropout: float = 0.1):
        super().__init__()
        self.dropout = dropout
        self.linear1 = nn.Linear(2 * in_features, hidden_dim)
        self.linear2 = nn.Linear(2 * hidden_dim, embedding_dim)
        self.decoder = nn.Linear(embedding_dim, in_features)

    def weighted_mean_aggregate(self, X: torch.Tensor, A: torch.Tensor) -> torch.Tensor:
        row_sums = A.abs().sum(dim=1, keepdim=True).clamp(min=1e-6)
        norm_A = A / row_sums
        return norm_A @ X

    def encode(self, X: torch.Tensor, A: torch.Tensor) -> torch.Tensor:
        agg1 = self.weighted_mean_aggregate(X, A)
        concat1 = torch.cat([X, agg1], dim=1)
        h1 = F.relu(self.linear1(concat1))
        h1 = F.dropout(h1, p=self.dropout, training=self.training)

        agg2 = self.weighted_mean_aggregate(h1, A)
        concat2 = torch.cat([h1, agg2], dim=1)
        z = self.linear2(concat2)
        return z

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    def forward(self, X: torch.Tensor, A: torch.Tensor):
        z = self.encode(X, A)
        x_hat = self.decode(z)
        return x_hat, z


class GATStationModel(nn.Module):
    def __init__(
        self,
        in_features: int,
        hidden_dim: int,
        embedding_dim: int,
        num_heads: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.dropout = dropout
        self.proj = nn.Linear(in_features, self.head_dim * num_heads)
        self.attn = nn.Parameter(torch.randn(num_heads, 2 * self.head_dim))
        self.linear2 = nn.Linear(self.head_dim * num_heads, embedding_dim)
        self.decoder = nn.Linear(embedding_dim, in_features)

    def encode(self, X: torch.Tensor, A: torch.Tensor) -> torch.Tensor:
        n_nodes = X.shape[0]
        H = self.proj(X)
        H = H.view(n_nodes, self.num_heads, self.head_dim)

        mask = (A.abs() > 0).float()
        mask.fill_diagonal_(1.0)

        outputs = []
        for h in range(self.num_heads):
            Hh = H[:, h, :]
            src_feat = Hh.unsqueeze(1).expand(n_nodes, n_nodes, -1)
            dst_feat = Hh.unsqueeze(0).expand(n_nodes, n_nodes, -1)
            concat = torch.cat([src_feat, dst_feat], dim=-1)
            e = F.leaky_relu((concat * self.attn[h]).sum(dim=-1))
            sign_bias = torch.sign(A) * torch.log1p(A.abs())
            e = e + sign_bias
            e = e.masked_fill(mask == 0, float("-inf"))
            alpha = F.softmax(e, dim=1)
            alpha = F.dropout(alpha, p=self.dropout, training=self.training)
            out_h = F.elu(alpha @ Hh)
            outputs.append(out_h)

        h1 = torch.cat(outputs, dim=1)
        z = self.linear2(h1)
        return z

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    def forward(self, X: torch.Tensor, A: torch.Tensor):
        z = self.encode(X, A)
        x_hat = self.decode(z)
        return x_hat, z
