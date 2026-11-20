"""GraphSAGE static GNN detector.

A static graph neural network that learns the wallet-transaction network
structure via neighbourhood aggregation (torch_geometric.nn.GraphSAGE). Unlike
the classical baselines, this uses the graph edges, so it overrides the
feature-only path in BaseDetector while preserving the same scoring contract:
one finite score per input in [0, 1], no graph mutation, deterministic under a
fixed seed, unknown-id rejection, and save/load round-trip.

Requires the `[graphml]` extra (torch, torch-geometric). Validated on
torch 2.13.0 + torch-geometric 2.8.1 (CPU).
"""
from __future__ import annotations

import os
import pickle
from typing import Sequence

import numpy as np

from bfp.contracts import GraphArtifacts, SplitAssignment

from .base import BaseDetector


class GraphSageDetector(BaseDetector):
    """Static GNN learning the wallet-transaction network structure.

    Transductive: trains on the labelled train nodes of the supplied graph, then
    caches a full-graph forward pass so `score(node_ids)` is a deterministic
    index into precomputed P(illicit). Handles class imbalance via a
    class-weighted cross-entropy loss.
    """

    model_id = "graphsage"

    def __init__(
        self,
        threshold: float = 0.5,
        hidden_dim: int = 128,
        num_layers: int = 2,
        epochs: int = 100,
        lr: float = 0.01,
        weight_decay: float = 5e-4,
        dropout: float = 0.5,
        seed: int = 42,
    ) -> None:
        super().__init__(threshold=threshold)
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.epochs = epochs
        self.lr = lr
        self.weight_decay = weight_decay
        self.dropout = dropout
        self.seed = seed
        # Cached graph tensors + precomputed scores (set at fit/load time).
        self._edge_index: np.ndarray | None = None
        self._cached_scores: np.ndarray | None = None
        self._in_dim: int | None = None

    # ----- training -----
    def fit(
        self,
        train: GraphArtifacts,
        split: SplitAssignment,
        class_weights: np.ndarray | None = None,
    ) -> None:
        import torch
        import torch.nn.functional as F
        from torch_geometric.nn import GraphSAGE

        self._set_seed()

        features = np.asarray(train.node_features, dtype=np.float32)
        labels = np.asarray(train.labels)
        edge_index = np.asarray(train.edge_index, dtype=np.int64)

        # Cache COPIES so later scoring never touches the caller's graph.
        self._features = features.copy()
        self._edge_index = edge_index.copy()
        self._num_nodes = int(train.num_nodes)
        self._in_dim = int(features.shape[1])

        x = torch.from_numpy(features)
        ei = torch.from_numpy(edge_index)
        y = torch.from_numpy(labels.astype(np.int64))

        train_ids = np.asarray(split.train_nodes, dtype=np.int64)
        known = train_ids[labels[train_ids] != -1]
        train_mask = torch.from_numpy(known.astype(np.int64))

        # Class weights for imbalance: default to inverse-frequency if not given.
        if class_weights is not None:
            weight = torch.tensor(np.asarray(class_weights, dtype=np.float32))
        else:
            y_known = labels[known]
            counts = np.array([(y_known == 0).sum(), (y_known == 1).sum()], dtype=np.float32)
            counts = np.clip(counts, 1.0, None)
            inv = counts.sum() / (2.0 * counts)
            weight = torch.tensor(inv, dtype=torch.float32)

        model = GraphSAGE(
            in_channels=self._in_dim,
            hidden_channels=self.hidden_dim,
            num_layers=self.num_layers,
            out_channels=2,
            dropout=self.dropout,
        )
        optim = torch.optim.Adam(
            model.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )

        model.train()
        for _ in range(self.epochs):
            optim.zero_grad()
            logits = model(x, ei)
            loss = F.cross_entropy(logits[train_mask], y[train_mask], weight=weight)
            loss.backward()
            optim.step()

        self._model = model
        self._cached_scores = self._compute_scores(model, x, ei)

    # ----- scoring -----
    def score(self, node_ids: Sequence[int]) -> np.ndarray:
        if self._cached_scores is None:
            raise RuntimeError(f"{self.model_id}: score called before fit")

        ids = np.asarray(list(node_ids), dtype=np.int64)
        if ids.size == 0:
            return np.empty((0,), dtype=np.float64)

        invalid = ids[(ids < 0) | (ids >= self._num_nodes)]
        if invalid.size > 0:
            raise KeyError(
                f"{self.model_id}: unknown node id(s) {invalid.tolist()} "
                f"outside [0, {self._num_nodes})"
            )

        raw = self._cached_scores[ids]
        return self._finalize_scores(raw, expected_len=ids.size)

    def score_graph(self, graph: GraphArtifacts) -> np.ndarray:
        """Run the trained model on ``graph`` itself and score every node in it.

        Unlike ``score`` (an index into the fit-time cache), this does a fresh
        forward pass over the given graph's features and edges, so explainers
        can score perturbed subgraphs. The input graph is never mutated.
        """
        import torch

        if self._model is None:
            raise RuntimeError(f"{self.model_id}: score_graph called before fit")
        n = int(graph.num_nodes)
        if n == 0:
            return np.empty((0,), dtype=np.float64)
        feats = np.array(graph.node_features, dtype=np.float32, copy=True)
        if feats.ndim != 2 or feats.shape[1] != self._in_dim:
            raise ValueError(
                f"{self.model_id}: expected {self._in_dim} features per node, "
                f"got shape {feats.shape}"
            )
        ei = np.array(graph.edge_index, dtype=np.int64, copy=True).reshape(2, -1)
        raw = self._compute_scores(self._model, torch.from_numpy(feats), torch.from_numpy(ei))
        return self._finalize_scores(raw, expected_len=n)

    def _compute_scores(self, model, x, ei) -> np.ndarray:
        """Full-graph forward pass -> P(illicit) per node (deterministic, no grad)."""
        import torch

        model.eval()
        with torch.no_grad():
            logits = model(x, ei)
            proba = torch.softmax(logits, dim=1)[:, 1]
        return proba.detach().cpu().numpy().astype(np.float64)

    def _set_seed(self) -> None:
        import torch

        # Seeding numpy + torch is sufficient for reproducible CPU results within
        # tolerance. We deliberately do NOT call
        # torch.use_deterministic_algorithms(True) here: it disables fast kernels
        # and slows training substantially for no practical gain on this workload.
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)

    # ----- persistence -----
    def save(self, path: str) -> None:
        import torch

        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        state = {
            "model_id": self.model_id,
            "threshold": self._threshold,
            "hyper": {
                "hidden_dim": self.hidden_dim,
                "num_layers": self.num_layers,
                "dropout": self.dropout,
                "in_dim": self._in_dim,
            },
            "state_dict": None if self._model is None else self._model.state_dict(),
            "features": self._features,
            "edge_index": self._edge_index,
            "num_nodes": self._num_nodes,
            "cached_scores": self._cached_scores,
        }
        with open(path, "wb") as fh:
            pickle.dump(state, fh)

    @classmethod
    def load(cls, path: str) -> "GraphSageDetector":
        import torch
        from torch_geometric.nn import GraphSAGE

        with open(path, "rb") as fh:
            state = pickle.load(fh)

        obj = cls(threshold=state["threshold"])
        h = state["hyper"]
        obj.hidden_dim = h["hidden_dim"]
        obj.num_layers = h["num_layers"]
        obj.dropout = h["dropout"]
        obj._in_dim = h["in_dim"]
        obj._features = state["features"]
        obj._edge_index = state["edge_index"]
        obj._num_nodes = state["num_nodes"]
        obj._cached_scores = state["cached_scores"]

        if state["state_dict"] is not None and obj._in_dim is not None:
            model = GraphSAGE(
                in_channels=obj._in_dim,
                hidden_channels=obj.hidden_dim,
                num_layers=obj.num_layers,
                out_channels=2,
                dropout=obj.dropout,
            )
            model.load_state_dict(state["state_dict"])
            model.eval()
            obj._model = model
        return obj