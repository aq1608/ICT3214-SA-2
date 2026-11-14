"""Classical feature-based baselines.

RandomForestDetector is the supervised, class-weighted baseline that the graph
and temporal models must beat on illicit-class AUPRC. IsolationForestDetector is
an unsupervised anomaly-detection control. Both operate purely on the node
feature matrix via scikit-learn, so they depend only on `bfp.contracts` (not on
Member 1's real graph) and can be developed and tested against a mock graph.
"""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import IsolationForest, RandomForestClassifier

from .base import BaseDetector


class RandomForestDetector(BaseDetector):
    """Random Forest baseline (class-weighted).

    Supervised classifier on node features; handles the extreme class imbalance
    via `class_weight="balanced"` (further reweighted by any `class_weights`
    passed to `fit`). Exposes P(illicit) as the positive-class probability.
    """

    model_id = "random_forest"

    def __init__(
        self,
        threshold: float = 0.5,
        n_estimators: int = 200,
        max_depth: int | None = None,
        random_state: int = 42,
    ) -> None:
        super().__init__(threshold=threshold)
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.random_state = random_state
        self._pos_col: int | None = None

    def _extra_state(self) -> dict:
        return {"_pos_col": self._pos_col}

    def _fit_model(
        self, X: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None
    ) -> None:
        self._model = RandomForestClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            class_weight="balanced",
            random_state=self.random_state,
            n_jobs=-1,
        )
        self._model.fit(X, y, sample_weight=sample_weight)
        # Remember which column corresponds to the illicit class (label 1).
        self._pos_col = int(np.where(self._model.classes_ == 1)[0][0]) \
            if 1 in self._model.classes_ else None

    def _predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self._model is None:
            raise RuntimeError("random_forest: model not fitted")
        proba = self._model.predict_proba(X)
        if self._pos_col is None:
            # Training data contained no illicit samples -> P(illicit)=0.
            return np.zeros((X.shape[0],), dtype=np.float64)
        return proba[:, self._pos_col]


class IsolationForestDetector(BaseDetector):
    """Isolation Forest anomaly baseline / control.

    Unsupervised: learns "normal" structure and scores outliers. The raw
    anomaly score is mapped to [0, 1] so higher means more anomalous (more
    likely illicit), satisfying the scoring contract.
    """

    model_id = "isolation_forest"

    def __init__(
        self,
        threshold: float = 0.5,
        n_estimators: int = 200,
        contamination: float | str = "auto",
        random_state: int = 42,
    ) -> None:
        super().__init__(threshold=threshold)
        self.n_estimators = n_estimators
        self.contamination = contamination
        self.random_state = random_state

    def _fit_model(
        self, X: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None
    ) -> None:
        # Unsupervised: labels are ignored. Fit on all provided feature rows.
        self._model = IsolationForest(
            n_estimators=self.n_estimators,
            contamination=self.contamination,
            random_state=self.random_state,
            n_jobs=-1,
        )
        self._model.fit(X)

    def _predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self._model is None:
            raise RuntimeError("isolation_forest: model not fitted")
        # score_samples: higher = more normal. Negate so higher = more anomalous,
        # then squash to [0, 1] with a logistic map (monotonic, contract-safe).
        anomaly = -self._model.score_samples(X)
        return 1.0 / (1.0 + np.exp(-anomaly))