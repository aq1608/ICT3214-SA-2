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
        recency_half_life: float | None = None,
    ) -> None:
        super().__init__(threshold=threshold)
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.random_state = random_state
        # Temporal sample weighting (Chia et al. 2026): a row's weight halves for
        # every `recency_half_life` time steps it lies before the newest train step.
        self.recency_half_life = recency_half_life
        self._pos_col: int | None = None

    def _row_weights(self, train, rows: np.ndarray) -> np.ndarray | None:
        if not self.recency_half_life:
            return None
        ts = np.asarray(train.time_step, dtype=np.float64)[rows]
        return 0.5 ** ((ts.max() - ts) / float(self.recency_half_life))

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

#: Validation grid for TunedRandomForestDetector: (n_estimators, max_depth) pairs -
#: ours (200, unlimited) and Chia et al. 2026's (300, 30) - times recency half-lives
#: in time steps (None = no recency weighting).
RF_GRID = {
    "trees": [(200, None), (300, 30)],
    "recency_half_life": [None, 10.0, 5.0, 3.0],
}


class TunedRandomForestDetector(RandomForestDetector):
    """Random Forest whose size and recency weighting are chosen on validation.

    When ``fit`` gets a split with a labelled validation set (both classes), it
    trains one forest per grid point on the train nodes, keeps the one with the
    best validation illicit AUPRC and remembers its settings in ``best_params_``.
    Without validation (the train+val refit) it trains once with ``best_params_``.
    The test split is never used.
    """

    model_id = "random_forest_tuned"

    def __init__(self, threshold: float = 0.5, random_state: int = 42,
                 grid: dict | None = None) -> None:
        super().__init__(threshold=threshold, random_state=random_state)
        self.grid = grid or RF_GRID
        self.best_params_: dict | None = None
        self.grid_results_: list[dict] = []

    def _extra_state(self) -> dict:
        return {**super()._extra_state(), "best_params_": self.best_params_,
                "grid_results_": self.grid_results_}

    def _apply(self, params: dict) -> None:
        self.n_estimators = int(params["n_estimators"])
        self.max_depth = params["max_depth"]
        self.recency_half_life = params["recency_half_life"]

    def fit(self, train, split, class_weights=None) -> None:
        from sklearn.metrics import average_precision_score

        labels = np.asarray(train.labels)
        val = np.asarray(split.val_nodes, dtype=np.int64)
        val = val[labels[val] != -1]
        if val.size == 0 or len(np.unique(labels[val])) < 2:
            if self.best_params_:
                self._apply(self.best_params_)
            super().fit(train, split, class_weights=class_weights)
            return

        best = None
        self.grid_results_ = []
        for n_est, depth in self.grid["trees"]:
            for hl in self.grid["recency_half_life"]:
                params = {"n_estimators": n_est, "max_depth": depth, "recency_half_life": hl}
                self._apply(params)
                super().fit(train, split, class_weights=class_weights)
                auprc = float(average_precision_score(labels[val], self.score(val)))
                self.grid_results_.append({**params, "val_auprc": auprc})
                if best is None or auprc > best[0]:
                    best = (auprc, params, self._model, self._pos_col)
        _, self.best_params_, self._model, self._pos_col = best
        self._apply(self.best_params_)
