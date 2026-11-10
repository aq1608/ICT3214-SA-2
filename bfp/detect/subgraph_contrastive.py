"""Subgraph-Contrastive detector - SOTA target.

Learns illicit *subgraph topology* and is expected to be the strongest model
(the "outperform SOTA" bonus target). The approach: a GraphSAGE encoder is
trained with a combined objective - supervised class-weighted cross-entropy on
the labelled nodes PLUS a node-level contrastive term that pulls each node's
embedding toward an augmented view of itself (feature masking) and apart from
other nodes (an SGC/GraphCL-style self-supervised signal). The contrastive term
makes embeddings robust to the feature obfuscation launderers use, which is the
documented motivation for subgraph-contrastive learning on Elliptic2.

Core PyG only (no `torch-sparse` / `torch-geometric-temporal`), so it installs
on the project's torch 2.13. Same `DetectorInference` contract as every other
detector. Elliptic2 subgraph training can be layered on later via the
`SubgraphSplitterImpl` membership table once that dataset lands.
"""
from __future__ import annotations

import numpy as np

from bfp.contracts import GraphArtifacts, SplitAssignment

from .base import BaseDetector


class SubgraphContrastiveDetector(BaseDetector):
    """Contrastive GraphSAGE encoder + classifier head. Member 4."""

    model_id = "subgraph_contrastive"

    def __init__(
        self,
        threshold: float = 0.5,
        hidden_dim: int = 128,
        num_layers: int = 2,
        epochs: int = 120,
        lr: float = 0.01,
        weight_decay: float = 5e-4,
        dropout: float = 0.5,
        contrastive_weight: float = 0.5,
        mask_rate: float = 0.2,
        temperature: float = 0.5,
        seed: int = 42,
    ) -> None:
        super().__init__(threshold=threshold)
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.epochs = epochs
        self.lr = lr
        self.weight_decay = weight_decay
        self.dropout = dropout
        self.contrastive_weight = contrastive_weight
        self.mask_rate = mask_rate
        self.temperature = temperature
        self.seed = seed
        self._cached_scores: np.ndarray | None = None
        self._in_dim: int | None = None

    def fit(
        self,
        train: GraphArtifacts,
        split: SplitAssignment,
        class_weights: np.ndarray | None = None,
    ) -> None:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
        from torch_geometric.nn import GraphSAGE

        np.random.seed(self.seed)
        torch.manual_seed(self.seed)

        feats = np.asarray(train.node_features, dtype=np.float32)
        labels = np.asarray(train.labels)
        edge_index = np.asarray(train.edge_index, dtype=np.int64)

        self._features = feats.copy()
        self._num_nodes = int(train.num_nodes)
        self._in_dim = int(feats.shape[1])

        x = torch.from_numpy(feats)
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

        encoder = GraphSAGE(self._in_dim, self.hidden_dim, self.num_layers,
                            out_channels=self.hidden_dim, dropout=self.dropout)
        head = nn.Linear(self.hidden_dim, 2)
        proj = nn.Linear(self.hidden_dim, self.hidden_dim)
        params = list(encoder.parameters()) + list(head.parameters()) + list(proj.parameters())
        optim = torch.optim.Adam(params, lr=self.lr, weight_decay=self.weight_decay)

        def nt_xent(z1, z2, temp):
            # sampled subset for a tractable contrastive loss on large graphs
            m = z1.shape[0]
            idx = torch.randperm(m)[: min(1024, m)]
            a = F.normalize(z1[idx], dim=1)
            b = F.normalize(z2[idx], dim=1)
            logits = a @ b.t() / temp
            target = torch.arange(a.shape[0])
            return 0.5 * (F.cross_entropy(logits, target) + F.cross_entropy(logits.t(), target))

        encoder.train(); head.train(); proj.train()
        for _ in range(self.epochs):
            optim.zero_grad()
            h = encoder(x, ei)
            logits = head(h)
            sup = F.cross_entropy(logits[mask], y[mask], weight=weight)
            # augmented view: random feature masking
            drop = (torch.rand_like(x) > self.mask_rate).float()
            h2 = encoder(x * drop, ei)
            con = nt_xent(proj(h), proj(h2), self.temperature)
            (sup + self.contrastive_weight * con).backward()
            optim.step()

        self._model = (encoder, head)
        encoder.eval(); head.eval()
        with torch.no_grad():
            scores = torch.softmax(head(encoder(x, ei)), dim=1)[:, 1]
        self._cached_scores = scores.cpu().numpy().astype(np.float64)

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

    def _extra_state(self) -> dict:
        return {"_cached_scores": self._cached_scores, "_in_dim": self._in_dim}