"""Shared detector base implementing the DetectorInference contract.

The base centralises the scoring-contract guarantees so every detector inherits
them (Requirements 4.2-4.4, 4.7-4.9):

- `score(node_ids)` returns one finite score per input id, in input order, in
  [0, 1], with no NaN/inf (Property 8 - score range);
- scoring never mutates the input graph (Property 8 - purity);
- unknown node ids are rejected with a clear error and no partial scores;
- `score_graph` scores every node in the graph;
- `save`/`load` round-trip the fitted model.

Subclasses implement `_fit_model(X, y, sample_weight)` and
`_predict_proba(X) -> P(illicit)`. The base handles graph bookkeeping, input
validation, determinism, and persistence. The baseline/GraphSAGE and
temporal/subgraph detectors build on this.
"""
from __future__ import annotations

import os
import pickle
from typing import Sequence

import numpy as np

from bfp.contracts import GraphArtifacts, SplitAssignment


class BaseDetector:
    """Base class for feature-based detectors.

    Subclasses set `model_id` and implement `_fit_model` / `_predict_proba`.
    GNN detectors may instead override `fit` / `score_graph` directly, but must
    preserve the scoring contract enforced by `_finalize_scores`.
    """

    model_id: str = "base"

    def __init__(self, threshold: float = 0.5) -> None:
        self._threshold = float(threshold)
        self._model = None
        # Feature matrix captured at fit time so `score(node_ids)` can map ids
        # to feature rows without holding a reference to the (mutable) caller graph.
        self._features: np.ndarray | None = None
        self._num_nodes: int = 0

    # ----- DetectorInference contract -----
    @property
    def threshold(self) -> float:
        return self._threshold

    def fit(
        self,
        train: GraphArtifacts,
        split: SplitAssignment,
        class_weights: np.ndarray | None = None,
    ) -> None:
        """Fit on the labelled training nodes from `split`.

        Trains only on nodes in `split.train_nodes` that carry a known label
        (0 or 1). Caches a COPY of the node-feature matrix so later `score`
        calls never touch the caller's graph object.
        """
        features = np.asarray(train.node_features, dtype=np.float64)
        labels = np.asarray(train.labels)

        self._features = features.copy()
        self._num_nodes = int(train.num_nodes)

        train_ids = np.asarray(split.train_nodes, dtype=np.int64)
        known = train_ids[labels[train_ids] != -1]
        X = features[known]
        y = labels[known].astype(np.int64)

        sample_weight = None
        if class_weights is not None:
            cw = np.asarray(class_weights, dtype=np.float64)
            # class_weights indexed by class label {0, 1}
            sample_weight = cw[y]
        extra = self._row_weights(train, known)
        if extra is not None:
            sample_weight = extra if sample_weight is None else sample_weight * extra

        self._fit_model(X, y, sample_weight)

    def _row_weights(self, train: GraphArtifacts, rows: np.ndarray) -> np.ndarray | None:
        """Optional per-row training weights (e.g. recency). Default: none."""
        return None

    def score(self, node_ids: Sequence[int]) -> np.ndarray:
        """Return P(illicit) in [0, 1] for each node id, in input order."""
        if self._features is None:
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

        # Read from the cached copy -> no mutation of any caller graph.
        X = self._features[ids]
        raw = self._predict_proba(X)
        return self._finalize_scores(raw, expected_len=ids.size)

    def score_graph(self, graph: GraphArtifacts) -> np.ndarray:
        """Return P(illicit) in [0, 1] for every node of ``graph`` itself.

        Uses the given graph's features (not the ones cached at fit time), so
        explainers that score masked copies of a graph see the effect.
        """
        if self._model is None:
            raise RuntimeError(f"{self.model_id}: score called before fit")
        X = np.asarray(graph.node_features, dtype=np.float64)
        return self._finalize_scores(self._predict_proba(X), expected_len=int(graph.num_nodes))

    def save(self, path: str) -> None:
        """Persist the fitted model and cached features to `path`."""
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        state = {
            "model_id": self.model_id,
            "threshold": self._threshold,
            "model": self._model,
            "features": self._features,
            "num_nodes": self._num_nodes,
            "extra": self._extra_state(),
        }
        with open(path, "wb") as fh:
            pickle.dump(state, fh)

    @classmethod
    def load(cls, path: str) -> "BaseDetector":
        """Load a detector previously written by `save`."""
        with open(path, "rb") as fh:
            state = pickle.load(fh)
        obj = cls(threshold=state["threshold"])
        obj.model_id = state["model_id"]
        obj._model = state["model"]
        obj._features = state["features"]
        obj._num_nodes = state["num_nodes"]
        obj._restore_extra_state(state.get("extra", {}))
        return obj

    # ----- subclass persistence hooks -----
    def _extra_state(self) -> dict:
        """Subclass-specific fields to persist. Override to add state."""
        return {}

    def _restore_extra_state(self, extra: dict) -> None:
        """Restore subclass-specific fields produced by `_extra_state`."""
        for key, value in extra.items():
            setattr(self, key, value)

    # ----- helpers for subclasses -----
    @staticmethod
    def _finalize_scores(raw: np.ndarray, expected_len: int) -> np.ndarray:
        """Validate and clip raw model output to the scoring contract."""
        scores = np.asarray(raw, dtype=np.float64).reshape(-1)
        if scores.shape[0] != expected_len:
            raise ValueError(
                f"model produced {scores.shape[0]} scores for {expected_len} inputs"
            )
        if not np.isfinite(scores).all():
            raise ValueError("model produced non-finite (NaN/inf) scores")
        # Guard against tiny numerical excursions outside [0, 1].
        return np.clip(scores, 0.0, 1.0)

    # ----- to be implemented by feature-based subclasses -----
    def _fit_model(
        self, X: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None
    ) -> None:
        raise NotImplementedError(f"bfp.detect.{self.model_id}._fit_model")

    def _predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return P(illicit) for each row of X."""
        raise NotImplementedError(f"bfp.detect.{self.model_id}._predict_proba")