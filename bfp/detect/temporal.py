"""Temporal GNN detector - TGAT-style time attention (Member 4).

Adds transaction *timing* to the static graph signal so time-based laundering
patterns are detectable. The published TGN/TGAT stack rides on
`torch-geometric-temporal`, which pins `torch-sparse` - and `torch-sparse` has
no prebuilt wheel for the project's torch 2.13 and will not compile without a
C++ toolchain (see the data hand-off and `requirements.lock`). TGN also needs a
timestamp per edge, while Elliptic only has 49 time-step snapshots with no
edges between them.

Documented deviation: rather than block the model on that dependency, this
detector implements a **temporal-attention GNN on core PyG only**: node
features are concatenated with a sinusoidal time-step encoding (TGAT's
functional time encoder), then passed through stacked `GATConv` layers. It is
trained **strict-inductively** (see `_inductive.py`): train-period subgraph
only, early stopping on validation AUPRC, threshold tuned on validation, and
`score_graph` runs the model on whatever graph it is given.
"""
from __future__ import annotations

import numpy as np

from bfp.contracts import GraphArtifacts

from ._inductive import InductiveGnnDetector


def time_encoding(time_step: np.ndarray, dim: int) -> np.ndarray:
    """Sinusoidal encoding of the time step (TGAT's functional time encoder)."""
    t = np.asarray(time_step, dtype=np.float64).reshape(-1, 1)
    freqs = 1.0 / (10000 ** (np.arange(0, dim, 2) / dim))
    ang = t * freqs
    enc = np.zeros((t.shape[0], dim), dtype=np.float32)
    enc[:, 0::2] = np.sin(ang)
    enc[:, 1::2] = np.cos(ang)
    return enc


def _gat_net(in_dim: int, hidden_dim: int, num_layers: int, heads: int, dropout: float):
    import torch.nn as nn
    import torch.nn.functional as F
    from torch_geometric.nn import GATConv

    class _GatNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.convs = nn.ModuleList()
            d = in_dim
            for _ in range(num_layers - 1):
                self.convs.append(GATConv(d, hidden_dim // heads, heads=heads, dropout=dropout))
                d = hidden_dim
            self.convs.append(GATConv(d, 2, heads=1, concat=True, dropout=dropout))

        def forward(self, x, edge_index):
            for i, conv in enumerate(self.convs):
                x = conv(x, edge_index)
                if i < len(self.convs) - 1:
                    x = F.elu(x)
                    x = F.dropout(x, p=dropout, training=self.training)
            return x

    return _GatNet()


class TemporalGnnDetector(InductiveGnnDetector):
    """Temporal-attention GNN (TGAT-style) on core PyG. Member 4."""

    model_id = "temporal_gnn"

    def __init__(self, threshold: float = 0.5, heads: int = 4, time_enc_dim: int = 16, **kwargs) -> None:
        kwargs.setdefault("loss", "focal")  # README spec: focal loss
        super().__init__(threshold=threshold, **kwargs)
        self.heads = heads
        self.time_enc_dim = time_enc_dim

    def _node_inputs(self, graph: GraphArtifacts) -> np.ndarray:
        feats = np.asarray(graph.node_features, dtype=np.float32)
        return np.hstack([feats, time_encoding(graph.time_step, self.time_enc_dim)]).astype(np.float32)

    def _build_module(self, in_dim: int):
        return _gat_net(in_dim, self.hidden_dim, self.num_layers, self.heads, self.dropout)

    def _hyper(self) -> dict:
        return {**super()._hyper(), "heads": self.heads, "time_enc_dim": self.time_enc_dim}
