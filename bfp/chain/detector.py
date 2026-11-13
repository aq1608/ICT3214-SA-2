"""Live-chain risk detector: AML typology rules + an Isolation Forest anomaly term.

Why not the Elliptic-trained winner? Elliptic's 166 features are anonymised and
cannot be recomputed from raw transactions, so a model trained on them cannot
score a new chain. The live demo therefore uses a transparent detector on
features that *can* be computed from any Bitcoin block (``bfp.chain.graph``):

* rules for well-documented laundering typologies - rapid pass-through,
  peel chains, fan-out (smurfing), sweep / consolidation - plus CTI
  proximity (hop distance) and exposure (haircut taint: the share of an
  address' funds that traces back to a listed address, capped at 6 hops so
  taint does not cascade through exchanges into ordinary users);
* an unsupervised Isolation Forest fitted on a warm-up window of background
  traffic, adding "how unusual is this address" on top.

``score = sigmoid(BIAS + sum(rule weights) + W_ANOMALY * anomaly)``. Each score
decomposes into named contributions (``explain``), which is what the live
dashboard shows as the explanation. It implements the shared
``DetectorInference`` contract, so ``StreamingScorerImpl`` wraps it unchanged.
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from bfp.contracts import GraphArtifacts

from .graph import FEATURES, NO_TAINT, LiveAddressGraph

__all__ = ["ChainRiskDetector", "RULES"]

_F = {name: i for i, name in enumerate(FEATURES)}
BIAS = -2.6
W_ANOMALY = 0.8
TAINT_W0 = 1.6          # taint weight at the listed address' first hop
TAINT_DECAY = 0.8
LISTED_W = 3.0          # a direct CTI hit is flagged on its own

#: rule id -> (description, weight). Weights are illustrative, documented, and tunable.
RULES: dict[str, tuple[str, float]] = {
    "rapid_pass_through": ("received and re-spent within 1 block", 0.8),
    "peel_chain": ("extends a peel chain (1 input, 2 outputs, small peel <= 25%) of length >= 2", 0.6),
    "fan_out": ("paid >= 6 distinct addresses in one transaction (smurfing)", 1.0),
    "sweep": ("moved everything to a single address right after receiving", 0.8),
    "consolidation": ("collected from >= 4 senders then swept onward within 2 blocks", 1.0),
    "taint": ("downstream of a CTI-listed address", TAINT_W0),
    "exposure": (">= 90% of its funds trace back to a CTI-listed address within 6 hops "
                 "(haircut taint)", 2.8),
    "listed": ("address is listed by a CTI feed", LISTED_W),
}


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


class ChainRiskDetector:
    """Rule + anomaly detector over a ``LiveAddressGraph`` (DetectorInference)."""

    def __init__(self, graph: LiveAddressGraph | None = None, threshold: float = 0.5,
                 seed: int = 42) -> None:
        self.graph = graph
        self._threshold = float(threshold)
        self.seed = seed
        self._iso = None
        self._iso_lo = 0.0
        self._iso_hi = 1.0
        self.fitted_on = 0

    # ----- contract properties ------------------------------------------ #
    @property
    def model_id(self) -> str:
        return "chain_rules_iforest"

    @property
    def threshold(self) -> float:
        return self._threshold

    # ----- anomaly component -------------------------------------------- #
    @staticmethod
    def _anomaly_view(x: np.ndarray) -> np.ndarray:
        """Features for the Isolation Forest: log-scaled, taint excluded (no CTI leak)."""
        cols = [i for n, i in _F.items() if n not in ("taint_hops", "dirty_share")]
        return np.log1p(np.clip(x[:, cols], 0, None))

    def fit_anomaly(self, x: np.ndarray | None = None) -> "ChainRiskDetector":
        """Fit the Isolation Forest on warm-up (background) traffic."""
        from sklearn.ensemble import IsolationForest

        if x is None:
            x = self.graph.features()
        if len(x) < 10:
            return self
        v = self._anomaly_view(x)
        self._iso = IsolationForest(n_estimators=200, random_state=self.seed).fit(v)
        raw = -self._iso.score_samples(v)               # higher = more anomalous
        self._iso_lo, self._iso_hi = float(np.percentile(raw, 50)), float(raw.max())
        self.fitted_on = len(x)
        return self

    def _anomaly(self, x: np.ndarray) -> np.ndarray:
        if self._iso is None or len(x) == 0:
            return np.zeros(len(x))
        raw = -self._iso.score_samples(self._anomaly_view(x))
        span = max(self._iso_hi - self._iso_lo, 1e-9)
        return np.clip((raw - self._iso_lo) / span, 0.0, 1.0)

    # ----- rules --------------------------------------------------------- #
    @staticmethod
    def rule_matrix(x: np.ndarray) -> dict[str, np.ndarray]:
        """Per-rule contribution (already weighted) for each feature row."""
        f = lambda n: x[:, _F[n]]                                   # noqa: E731
        spent = f("n_spend_tx") >= 1
        rapid = spent & (f("min_hold_blocks") <= 1)
        taint = f("taint_hops")
        listed = taint == 0
        downstream = (taint >= 1) & (taint < NO_TAINT)
        out = {
            "rapid_pass_through": rapid * RULES["rapid_pass_through"][1],
            "peel_chain": np.where(f("peel_chain_len") >= 2,
                                   RULES["peel_chain"][1] + 0.2 * np.clip(f("peel_chain_len") - 2, 0, 3),
                                   0.0),
            "fan_out": (f("max_fanout") >= 6) * RULES["fan_out"][1],
            "sweep": ((f("sweep") > 0) & rapid) * RULES["sweep"][1],
            "consolidation": ((f("n_senders") >= 4) & (f("sweep") > 0) & spent
                              & (f("min_hold_blocks") <= 2)) * RULES["consolidation"][1],
            "taint": np.where(downstream, TAINT_W0 * TAINT_DECAY ** np.clip(taint, 0, 30), 0.0),
            "listed": listed * LISTED_W,
            "exposure": (downstream & (taint <= 6) & (f("dirty_share") >= 0.9)) * RULES["exposure"][1],
        }
        return {k: np.asarray(v, dtype=np.float64) for k, v in out.items()}

    def _logits(self, x: np.ndarray) -> tuple[np.ndarray, dict[str, np.ndarray], np.ndarray]:
        rules = self.rule_matrix(x)
        anom = W_ANOMALY * self._anomaly(x)
        logit = BIAS + sum(rules.values()) + anom
        return logit, rules, anom

    # ----- DetectorInference -------------------------------------------- #
    def score(self, node_ids: Sequence[int]) -> np.ndarray:
        ids = [int(i) for i in node_ids]
        if not ids:
            return np.zeros(0)
        n = self.graph.num_nodes
        bad = [i for i in ids if not 0 <= i < n]
        if bad:
            raise KeyError(f"unknown node ids: {bad[:5]}")
        x = self.graph.features(ids)
        logit, _, _ = self._logits(x)
        s = _sigmoid(logit)
        # coinbase-only (miner) addresses are infrastructure, not suspects
        cb = np.array([self.graph.is_coinbase(i) and self.graph.taint_hops(i) == NO_TAINT
                       for i in ids])
        return np.where(cb, np.minimum(s, 0.01), s)

    def score_graph(self, graph: GraphArtifacts) -> np.ndarray:
        x = np.asarray(graph.node_features, dtype=np.float64)
        logit, _, _ = self._logits(x)
        return _sigmoid(logit)

    # ----- explanation --------------------------------------------------- #
    def explain(self, node_id: int) -> list[dict]:
        """Named contributions to the logit, largest first (only non-zero ones)."""
        x = self.graph.features([int(node_id)])
        _, rules, anom = self._logits(x)
        out = [{"rule": k, "why": RULES[k][0], "contribution": round(float(v[0]), 3)}
               for k, v in rules.items() if float(v[0]) > 0]
        if float(anom[0]) > 0.01:
            out.append({"rule": "anomaly", "why": "Isolation Forest: unusual vs. warm-up traffic",
                        "contribution": round(float(anom[0]), 3)})
        out.sort(key=lambda d: -d["contribution"])
        return out

    @staticmethod
    def logit_to_prob(logit: float) -> float:
        return 1.0 / (1.0 + math.exp(-logit))
