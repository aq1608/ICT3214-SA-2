"""Shared detector base implementing the DetectorInference contract.

Enforces (when implemented): one finite score per input in [0,1], no NaN/inf,
no graph mutation, deterministic under fixed seed, save/load round-trip, and
rejection of unknown node ids. See Requirements 4.2-4.4, 4.7-4.9.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from bfp.contracts import GraphArtifacts, SplitAssignment


class BaseDetector:
    """Base class for all detectors. Subclasses fill in fit/score/save/load."""

    model_id: str = "base"
    _threshold: float = 0.5

    @property
    def threshold(self) -> float:
        return self._threshold

    def fit(
        self,
        train: GraphArtifacts,
        split: SplitAssignment,
        class_weights: np.ndarray | None = None,
    ) -> None:
        raise NotImplementedError(f"bfp.detect.{self.model_id}.fit")

    def score(self, node_ids: Sequence[int]) -> np.ndarray:
        raise NotImplementedError(f"bfp.detect.{self.model_id}.score")

    def score_graph(self, graph: GraphArtifacts) -> np.ndarray:
        raise NotImplementedError(f"bfp.detect.{self.model_id}.score_graph")

    def save(self, path: str) -> None:
        raise NotImplementedError(f"bfp.detect.{self.model_id}.save")

    @classmethod
    def load(cls, path: str) -> "BaseDetector":
        raise NotImplementedError(f"bfp.detect.{cls.__name__}.load")
