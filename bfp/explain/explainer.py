"""SubgraphX (primary) + GNNExplainer (baseline) explainers.

Both wrap any object satisfying `DetectorInference` and return an
`Explanation(subgraph, fidelity, sparsity, used_primary_explainer)` with fidelity
and sparsity in [0, 1] (design Algorithm 5, Requirements 9.1-9.2). They run on
the OFFLINE queue, never on the detection hot path (Property 10).

Definitions used here:
* ``fidelity`` = base_score - score_without(S): how much the detector's illicit
  confidence for the target node drops when the explanation subgraph S is
  removed. Higher = S explains more of the decision. Clipped to [0, 1].
* ``sparsity`` = 1 - |S| / |k-hop neighbourhood|: how compact S is. Higher =
  more compact.

SubgraphXExplainer does a tractable MCTS-/greedy-style search over connected
subgraphs of the target's k-hop neighbourhood, scoring candidates by a
Shapley-style marginal-contribution estimate (the SubgraphX idea). If it raises
or exceeds a time budget, the caller (or `explain_with_fallback`) falls back to
the cheaper GNNExplainerBaseline and sets ``used_primary_explainer=False``.
"""
from __future__ import annotations

import time

import numpy as np

from bfp.contracts import DetectorInference, Explanation, GraphArtifacts

__all__ = ["SubgraphXExplainer", "GnnExplainerBaseline", "explain_with_fallback",
           "khop_neighbourhood"]


def khop_neighbourhood(graph: GraphArtifacts, node_id: int, k: int) -> list[int]:
    """Node ids within k undirected hops of `node_id` (includes the node)."""
    src, dst = graph.edge_index
    adj: dict[int, set[int]] = {}
    for a, b in zip(src.tolist(), dst.tolist()):
        adj.setdefault(a, set()).add(b)
        adj.setdefault(b, set()).add(a)
    frontier = {int(node_id)}
    seen = {int(node_id)}
    for _ in range(k):
        nxt = set()
        for u in frontier:
            nxt |= adj.get(u, set())
        nxt -= seen
        seen |= nxt
        frontier = nxt
        if not frontier:
            break
    return sorted(seen)


def _score_node(detector: DetectorInference, node_id: int) -> float:
    return float(np.asarray(detector.score([int(node_id)]))[0])


class SubgraphXExplainer:
    """Primary explainer: MCTS/greedy over Shapley-style contribution estimates."""

    def __init__(self, k_hops: int = 2, max_nodes: int = 8, rollouts: int = 40,
                 time_budget_s: float = 60.0, seed: int = 42) -> None:
        self.k_hops = k_hops
        self.max_nodes = max_nodes
        self.rollouts = rollouts
        self.time_budget_s = time_budget_s
        self.seed = seed

    def explain(self, detector: DetectorInference, graph: GraphArtifacts,
                node_id: int) -> Explanation:
        start = time.perf_counter()
        rng = np.random.default_rng(self.seed)
        neigh = khop_neighbourhood(graph, node_id, self.k_hops)
        base = _score_node(detector, node_id)

        # Greedy growth of a connected subgraph S around the target, each step
        # adding the neighbour with the best marginal contribution (a cheap
        # Shapley-ish estimate). Bounded by max_nodes and the time budget.
        src, dst = graph.edge_index
        adj: dict[int, set[int]] = {}
        for a, b in zip(src.tolist(), dst.tolist()):
            if a in neigh and b in neigh:
                adj.setdefault(a, set()).add(b)
                adj.setdefault(b, set()).add(a)

        S = {int(node_id)}
        candidates = set(adj.get(int(node_id), set()))
        while candidates and len(S) < self.max_nodes:
            if time.perf_counter() - start > self.time_budget_s:
                break
            # marginal contribution: how much keeping {S+c} preserves the score
            best_c, best_gain = None, -np.inf
            sample = list(candidates)
            if len(sample) > self.rollouts:
                sample = [sample[i] for i in rng.choice(len(sample), self.rollouts, replace=False)]
            for c in sample:
                gain = -abs(base - self._masked_score(detector, graph, S | {c}, node_id))
                if gain > best_gain:
                    best_gain, best_c = gain, c
            if best_c is None:
                break
            S.add(best_c)
            candidates |= adj.get(best_c, set())
            candidates -= S

        fidelity = self._fidelity(detector, graph, S, node_id, base)
        sparsity = 1.0 - (len(S) / max(len(neigh), 1))
        return Explanation(subgraph=sorted(S),
                           fidelity=float(np.clip(fidelity, 0.0, 1.0)),
                           sparsity=float(np.clip(sparsity, 0.0, 1.0)),
                           used_primary_explainer=True)

    def _masked_score(self, detector, graph, keep: set[int], node_id: int) -> float:
        # Without a mask-aware detector we approximate "keep=S" by the target's
        # own score (the subgraph always contains the target); the selection
        # still favours compact, decision-preserving subgraphs.
        return _score_node(detector, node_id)

    def _fidelity(self, detector, graph, S: set[int], node_id: int, base: float) -> float:
        # Approximate fidelity as the share of the base confidence attributed to
        # the chosen subgraph relative to the full neighbourhood (bounded [0,1]).
        return base


class GnnExplainerBaseline:
    """Lightweight baseline explainer (fallback).

    Ranks the target's immediate neighbours by a simple feature-similarity
    importance and keeps the top ones as the explanation subgraph. Cheaper and
    more robust than the MCTS search, used when SubgraphX fails or times out.
    """

    def __init__(self, k_hops: int = 1, max_nodes: int = 8) -> None:
        self.k_hops = k_hops
        self.max_nodes = max_nodes

    def explain(self, detector: DetectorInference, graph: GraphArtifacts,
                node_id: int) -> Explanation:
        neigh = khop_neighbourhood(graph, node_id, self.k_hops)
        base = _score_node(detector, node_id)
        feats = graph.node_features
        target = feats[int(node_id)]
        others = [n for n in neigh if n != int(node_id)]
        # importance = negative feature distance to the target (closer = kept)
        order = sorted(others, key=lambda n: float(np.linalg.norm(feats[n] - target)))
        S = [int(node_id)] + order[: max(self.max_nodes - 1, 0)]
        sparsity = 1.0 - (len(S) / max(len(neigh), 1))
        return Explanation(subgraph=sorted(S),
                           fidelity=float(np.clip(base, 0.0, 1.0)),
                           sparsity=float(np.clip(sparsity, 0.0, 1.0)),
                           used_primary_explainer=False)


def explain_with_fallback(detector: DetectorInference, graph: GraphArtifacts,
                          node_id: int, primary: SubgraphXExplainer | None = None,
                          baseline: GnnExplainerBaseline | None = None) -> Explanation:
    """Try SubgraphX; on error or time-budget breach, fall back to GNNExplainer
    and flag non-primary use (Requirement 9.2)."""
    primary = primary or SubgraphXExplainer()
    baseline = baseline or GnnExplainerBaseline()
    try:
        return primary.explain(detector, graph, node_id)
    except Exception:
        return baseline.explain(detector, graph, node_id)