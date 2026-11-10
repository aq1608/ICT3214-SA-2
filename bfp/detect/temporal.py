"""Temporal GNN detector - TGN/TGAT style.

Adds transaction *timing* to the static graph signal so time-based laundering
patterns are detectable. The published TGN/TGAT stack rides on
`torch-geometric-temporal`, which pins `torch-sparse` - and `torch-sparse` has
no prebuilt wheel for the project's torch 2.13 and will not compile without a
C++ toolchain (see the data hand-off and `pyproject.toml` `[temporal]` note).

Documented deviation: rather than block the fourth model on that dependency,
this detector implements a **temporal-attention GNN on core PyG only**: node
features are concatenated with a sinusoidal time-step encoding, then passed
through stacked `GATConv` layers (attention = the "T-GAT" idea), trained with a
class-weighted loss. It satisfies the same `DetectorInference` contract and the
"adds transaction timing" intent. If a torch ~2.1-2.3 environment with
`torch-geometric-temporal` becomes available, this class can be swapped for the
library TGN behind the identical interface.
"""
from __future__ import annotations

import numpy as np

from bfp.contracts import GraphArtifacts, SplitAssignment

from .base import BaseDetector


class TemporalGnnDetector(BaseDetector):
    """Temporal-attention GNN (TGAT-style) on core PyG."""

    model_id = "temporal_gnn"

    def __init__(
        self,
        threshold: float = 0.5,
        hidden_dim: int = 128,
        num_layers: int = 2,
        heads: int = 4,
        time_enc_dim: int = 16,
        epochs: int = 100,
        lr: float = 0.005,
        weight_decay: float = 5e-4,
        dropout: float = 0.5,
        seed: int = 42,
    ) -> None:
        super().__init__(threshold=threshold)
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.heads = heads
        self.time_enc_dim = time_enc_dim
        self.epochs = epochs
        self.lr = lr
        self.weight_decay = weight_decay
        self.dropout = dropout
        self.seed = seed
        self._edge_index: np.ndarray | None = None
        self._cached_scores: np.ndarray | None = None
        self._in_dim: int | None = None

    # ---- time encoding (sinusoidal, like TGAT's functional time encoder) ---
    def _time_features(self, time_step: np.ndarray) -> np.ndarray:
        t = np.asarray(time_step, dtype=np.float64).reshape(-1, 1)
        d = self.time_enc_dim
        freqs = 1.0 / (10000 ** (np.arange(0, d, 2) / d))
        ang = t * freqs
        enc = np.zeros((t.shape[0], d), dtype=np.float32)
        enc[:, 0::2] = np.sin(ang)
        enc[:, 1::2] = np.cos(ang)
        return enc

    def fit(
        self,
        train: GraphArtifacts,
        split: SplitAssignment,
        class_weights: np.ndarray | None = None,
    ) -> None:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
        from torch_geometric.nn import GATConv

        np.random.seed(self.seed)
        torch.manual_seed(self.seed)

        feats = np.asarray(train.node_features, dtype=np.float32)
        tenc = self._time_features(train.time_step)
        x_np = np.hstack([feats, tenc]).astype(np.float32)
        labels = np.asarray(train.labels)
        edge_index = np.asarray(train.edge_index, dtype=np.int64)

        self._features = x_np.copy()
        self._edge_index = edge_index.copy()
        self._num_nodes = int(train.num_nodes)
        self._in_dim = int(x_np.shape[1])

        x = torch.from_numpy(x_np)
        ei = torch.from_numpy(edge_index)
        y = torch.from_numpy(labels.astype(np.int64))
        train_ids = np.asarray(split.train_nodes, dtype=np.int64)
        known = train_ids[labels[train_ids] != -1]
        mask = torch.from_numpy(known.astype(np.int64))

        if class_weights is not None:
            weight = torch.tensor(np.asarray(class_weights, dtype=np.float32))
        else:
            yk = labels[known]
            counts = np.clip(np.array([(yk == 0).sum(), (yk == 1).sum()], np.float32), 1, None)
            weight = torch.tensor(counts.sum() / (2.0 * counts), dtype=torch.float32)

        class _Net(nn.Module):
            def __init__(self, in_dim, hid, layers, heads, dropout):
                super().__init__()
                self.convs = nn.ModuleList()
                d = in_dim
                for _ in range(layers - 1):
                    self.convs.append(GATConv(d, hid // heads, heads=heads, dropout=dropout))
                    d = hid
                self.convs.append(GATConv(d, 2, heads=1, concat=True, dropout=dropout))
                self.dropout = dropout

            def forward(self, x, ei):
                for i, conv in enumerate(self.convs):
                    x = conv(x, ei)
                    if i < len(self.convs) - 1:
                        x = F.elu(x)
                        x = F.dropout(x, p=self.dropout, training=self.training)
                return x

        model = _Net(self._in_dim, self.hidden_dim, self.num_layers, self.heads, self.dropout)
        optim = torch.optim.Adam(model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        model.train()
        for _ in range(self.epochs):
            optim.zero_grad()
            logits = model(x, ei)
            loss = F.cross_entropy(logits[mask], y[mask], weight=weight)
            loss.backward()
            optim.step()

        self._model = model
        model.eval()
        with torch.no_grad():
            self._cached_scores = torch.softmax(model(x, ei), dim=1)[:, 1].cpu().numpy().astype(np.float64)

    def score(self, node_ids):
        if self._cached_scores is None:
            raise RuntimeError(f"{self.model_id}: score called before fit")
        ids = np.asarray(list(node_ids), dtype=np.int64)
        if ids.size == 0:
            return np.empty((0,), dtype=np.float64)
        invalid = ids[(ids < 0) | (ids >= self._num_nodes)]
        if invalid.size > 0:
            raise KeyError(f"{self.model_id}: unknown node id(s) {invalid.tolist()}")
        return self._finalize_scores(self._cached_scores[ids], expected_len=ids.size)

    def score_graph(self, graph: GraphArtifacts) -> np.ndarray:
        return self.score(range(int(graph.num_nodes)))

    # Persistence: cache scores are enough to reproduce scoring deterministically.
    def _extra_state(self) -> dict:
        return {"_cached_scores": self._cached_scores, "_edge_index": self._edge_index,
                "_in_dim": self._in_dim}