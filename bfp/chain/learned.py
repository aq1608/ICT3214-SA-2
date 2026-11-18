"""Trained live-chain detector: a model fitted on simulator-generated, labelled chain data.

The rule detector (``bfp.chain.detector``) is hand-written and leans on the CTI
feed: taint and exposure need a listed address to start from. This detector is
the opposite on both counts. It is *learned* from labelled data that the
simulator generated in an earlier session (``scripts/train_chain_detector.py``),
and it sees **behaviour only** - the taint / exposure columns are never given to
it - so it can flag a laundering campaign whose ransom address no feed lists yet.

Features (all computable from any Bitcoin block, none from a feed):

* the address' own behaviour - the ten non-CTI columns of
  :data:`bfp.chain.graph.FEATURES`, counts and amounts log-scaled;
* one-hop context from :meth:`LiveAddressGraph.neighbour_features` - what the
  addresses that paid it look like (longest peel chain, widest fan-out, fastest
  turnaround, how many of them swept). This is what lets an address be judged
  the moment it *receives*: a peeled-off output or a mule has done nothing yet,
  but the address that paid it has.

The model is a Random Forest, the same family that wins the batch comparison.
It is trained on **snapshots**: one row per (address, block) holding the features
exactly as the monitor saw them when it scored that address, so training and
real-time scoring see the same kind of row. Implements ``DetectorInference``.

Only ``bfp.contracts`` and ``bfp.chain`` are imported (package rule).
"""
from __future__ import annotations

import os
import pickle
from typing import Sequence

import numpy as np

from bfp.contracts import GraphArtifacts

from .graph import FEATURES, NEIGHBOUR_FEATURES, LiveAddressGraph

__all__ = ["LearnedChainDetector", "BEHAVIOUR_FEATURES", "MODEL_FEATURES", "CTI_FEATURES",
           "DEFAULT_MODEL_PATH"]

#: Columns derived from the CTI feed: never shown to the trained model.
CTI_FEATURES: tuple[str, ...] = ("taint_hops", "dirty_share")
#: The address' own behaviour (subset of ``FEATURES``).
BEHAVIOUR_FEATURES: tuple[str, ...] = tuple(n for n in FEATURES if n not in CTI_FEATURES)
#: Model input order: own behaviour, then one-hop sender context.
MODEL_FEATURES: tuple[str, ...] = BEHAVIOUR_FEATURES + NEIGHBOUR_FEATURES
#: Where the monitor looks for a trained model.
DEFAULT_MODEL_PATH = os.path.join("artifacts", "checkpoints", "chain_model.pkl")

_LOG_SCALED = {"n_recv_tx", "n_spend_tx", "btc_in", "btc_out", "n_senders", "n_receivers",
               "max_fanout", "peel_chain_len", "nbr_max_peel_len", "nbr_max_fanout",
               "nbr_swept"}
_OWN = [FEATURES.index(n) for n in BEHAVIOUR_FEATURES]

#: plain-language name of each model feature (dashboard explanation chart)
FEATURE_LABELS = {
    "n_recv_tx": "Payments received",
    "n_spend_tx": "Payments sent",
    "btc_in": "BTC received",
    "btc_out": "BTC sent",
    "min_hold_blocks": "Fastest receive-to-spend (blocks)",
    "n_senders": "Distinct senders",
    "n_receivers": "Distinct recipients",
    "max_fanout": "Most recipients in one payment",
    "peel_chain_len": "Peel-chain length",
    "sweep": "Swept everything onward",
    "nbr_max_peel_len": "Paid by a peel-chain address",
    "nbr_max_fanout": "Paid by a fan-out address",
    "nbr_min_hold": "Sender's turnaround (blocks)",
    "nbr_swept": "Senders that swept",
}


def model_view(own: np.ndarray, nbr: np.ndarray) -> np.ndarray:
    """Model input from the graph's feature rows.

    ``own``: ``(n, len(FEATURES))`` rows of :meth:`LiveAddressGraph.features`;
    ``nbr``: ``(n, len(NEIGHBOUR_FEATURES))`` rows of ``neighbour_features``.
    Drops the CTI columns and log-scales the heavy-tailed counts / amounts.
    """
    own = np.asarray(own, dtype=np.float64).reshape(-1, len(FEATURES))
    nbr = np.asarray(nbr, dtype=np.float64).reshape(-1, len(NEIGHBOUR_FEATURES))
    x = np.concatenate([own[:, _OWN], nbr], axis=1)
    for j, name in enumerate(MODEL_FEATURES):
        if name in _LOG_SCALED:
            x[:, j] = np.log1p(np.clip(x[:, j], 0, None))
    return x


class LearnedChainDetector:
    """Random Forest over behavioural features of live-chain addresses."""

    model_id = "chain_trained_rf"

    def __init__(self, graph: LiveAddressGraph | None = None, threshold: float = 0.5,
                 seed: int = 42, n_estimators: int = 300) -> None:
        self.graph = graph
        self._threshold = float(threshold)
        self.seed = seed
        self.n_estimators = n_estimators
        self._model = None
        self._median = np.zeros(len(MODEL_FEATURES))    # background medians (explanations)
        self.meta: dict = {}

    @property
    def threshold(self) -> float:
        return self._threshold

    @threshold.setter
    def threshold(self, value: float) -> None:
        self._threshold = float(value)

    @property
    def fitted(self) -> bool:
        return self._model is not None

    # ----- training ------------------------------------------------------ #
    def fit(self, x: np.ndarray, y: np.ndarray) -> "LearnedChainDetector":
        """Fit on model-view rows ``x`` (see :func:`model_view`) and 0/1 labels ``y``."""
        from sklearn.ensemble import RandomForestClassifier

        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y).astype(int)
        if x.ndim != 2 or x.shape[1] != len(MODEL_FEATURES):
            raise ValueError(f"expected {len(MODEL_FEATURES)} feature columns, got {x.shape}")
        if y.min() == y.max():
            raise ValueError("need both licit and illicit rows to train")
        self._model = RandomForestClassifier(
            n_estimators=self.n_estimators, min_samples_leaf=2, class_weight="balanced_subsample",
            random_state=self.seed, n_jobs=-1).fit(x, y)
        self._model.n_jobs = 1     # scoring a few rows per block: threads only add latency
        self._median = np.median(x[y == 0], axis=0)
        return self

    # ----- scoring ------------------------------------------------------- #
    def score_view(self, x: np.ndarray) -> np.ndarray:
        """P(illicit) for model-view rows."""
        if self._model is None:
            raise RuntimeError("LearnedChainDetector is not fitted")
        x = np.asarray(x, dtype=np.float64).reshape(-1, len(MODEL_FEATURES))
        if len(x) == 0:
            return np.zeros(0)
        return self._model.predict_proba(x)[:, 1]

    def _view(self, ids: Sequence[int]) -> np.ndarray:
        return model_view(self.graph.features(ids), self.graph.neighbour_features(ids))

    def score(self, node_ids: Sequence[int]) -> np.ndarray:
        ids = [int(i) for i in node_ids]
        if not ids:
            return np.zeros(0)
        n = self.graph.num_nodes
        bad = [i for i in ids if not 0 <= i < n]
        if bad:
            raise KeyError(f"unknown node ids: {bad[:5]}")
        s = self.score_view(self._view(ids))
        # coinbase-only (miner) addresses are infrastructure, not suspects (same as the rules)
        cb = np.array([self.graph.is_coinbase(i) for i in ids])
        return np.where(cb, np.minimum(s, 0.01), s)

    def score_graph(self, graph: GraphArtifacts) -> np.ndarray:
        """Own-behaviour-only scoring of a plain ``GraphArtifacts`` (no sender context)."""
        own = np.asarray(graph.node_features, dtype=np.float64)
        nbr = np.zeros((len(own), len(NEIGHBOUR_FEATURES)))
        nbr[:, NEIGHBOUR_FEATURES.index("nbr_min_hold")] = 99
        return self.score_view(model_view(own, nbr))

    # ----- explanation --------------------------------------------------- #
    def explain(self, node_id: int, top: int = 6) -> list[dict]:
        """Which features drove this address' score.

        Occlusion, like the batch pages: the score drop when one feature is
        reset to its typical (background-median) value. Largest first.
        """
        x = self._view([int(node_id)])
        base = float(self.score_view(x)[0])
        rows = np.repeat(x, len(MODEL_FEATURES), axis=0)
        rows[np.arange(len(MODEL_FEATURES)), np.arange(len(MODEL_FEATURES))] = self._median
        drop = base - self.score_view(rows)
        own = self.graph.features([int(node_id)])[0]
        nbr = self.graph.neighbour_features([int(node_id)])[0]
        raw = dict(zip(FEATURES, map(float, own))) | dict(zip(NEIGHBOUR_FEATURES, map(float, nbr)))
        out = [{"feature": n, "label": FEATURE_LABELS.get(n, n), "value": round(raw[n], 4),
                "contribution": round(float(d), 4)}
               for n, d in zip(MODEL_FEATURES, drop) if abs(float(d)) >= 0.005]
        out.sort(key=lambda d: -abs(d["contribution"]))
        return out[:top]

    def importances(self) -> dict[str, float]:
        if self._model is None:
            return {}
        return {n: round(float(v), 4) for n, v in
                sorted(zip(MODEL_FEATURES, self._model.feature_importances_), key=lambda kv: -kv[1])}

    # ----- persistence --------------------------------------------------- #
    def save(self, path: str = DEFAULT_MODEL_PATH) -> str:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "wb") as fh:
            pickle.dump({"model": self._model, "median": self._median,
                         "threshold": self._threshold, "seed": self.seed,
                         "features": list(MODEL_FEATURES), "meta": self.meta}, fh)
        return path

    @classmethod
    def load(cls, path: str = DEFAULT_MODEL_PATH,
             graph: LiveAddressGraph | None = None) -> "LearnedChainDetector":
        """Load a checkpoint written by :meth:`save` (our own training script only)."""
        with open(path, "rb") as fh:
            state = pickle.load(fh)
        if list(state.get("features", [])) != list(MODEL_FEATURES):
            raise ValueError("checkpoint was trained on a different feature set; "
                             "re-run scripts/train_chain_detector.py")
        det = cls(graph=graph, threshold=state["threshold"], seed=state.get("seed", 42))
        det._model, det._median, det.meta = state["model"], state["median"], state.get("meta", {})
        det._model.n_jobs = 1
        return det
