"""SubgraphX (primary) + GNNExplainer (baseline) explainers (Member 5).

SubgraphX returns a connected subgraph with fidelity, sparsity in [0,1]. On
failure or >60s budget, fall back to GNNExplainer and flag non-primary use.
See design Algorithm 5 and Requirements 9.1, 9.2.

Both explainers are **model-agnostic**: they only call the documented
``DetectorInference.score_graph`` on perturbed copies of the target's
computation graph, so they work for whichever detector wins (GNN or not).

* Computation graph: the target's ``num_hops`` undirected neighbourhood,
  nearest first, capped at ``max_comp_nodes`` (stays connected). It is passed
  to the detector as a small relabelled ``GraphArtifacts``.
* Removing a node = zeroing its feature row and dropping its edges (the
  "zero filling" of the SubgraphX paper). The target node itself stays in the
  graph so its score can be read, but its features are zeroed when excluded.
* Value of a node set = the detector's probability for the class it predicts
  on the full computation graph.
* Fidelity (Fidelity+) = value(full) - value(without the explanation), clipped
  to [0, 1]; sparsity = 1 - |explanation| / |computation graph|.

SubgraphX (Yuan et al., 2021, arXiv:2102.05152): Monte-Carlo tree search
over connected subgraphs, pruning one node at a time (highest degree first)
and keeping the target's component, scored by a Monte-Carlo estimate of the
subgraph's Shapley value against its neighbours.

GNNExplainer baseline (Ying et al., 2019, arXiv:1903.03894): the same
objective - keep the prediction with a small, near-binary mask - but optimised
over a *node* mask with SPSA gradient estimates instead of backpropagation,
because the detector is a black box behind ``score_graph``.
"""
from __future__ import annotations

import math
import time
from dataclasses import replace

import numpy as np

from bfp.contracts import DetectorInference, Explanation, GraphArtifacts

from ._graph import component_of, computation_graph, induced_edges


class ExplanationTimeout(TimeoutError):
    """SubgraphX ran past its time budget."""


class _Masker:
    """Scores the target on its computation graph with only some nodes kept."""

    def __init__(self, detector: DetectorInference, graph: GraphArtifacts, node_id: int,
                 num_hops: int, max_comp_nodes: int, deadline: float | None = None,
                 batch_size: int = 64) -> None:
        self.detector = detector
        self.batch_size = max(1, int(batch_size))
        self.nodes = computation_graph(graph, node_id, num_hops, max_comp_nodes)
        self.m = len(self.nodes)
        self.target = 0  # BFS order puts the root first
        self.edges = induced_edges(graph, self.nodes)
        self.x = np.asarray(graph.node_features[self.nodes], dtype=np.float32)
        self.base = GraphArtifacts(
            edge_index=self.edges,
            node_features=self.x,
            time_step=np.asarray(graph.time_step[self.nodes]),
            labels=np.asarray(graph.labels[self.nodes]),
            node_ids=np.arange(self.m, dtype=np.int64),
            provenance=np.asarray(graph.provenance[self.nodes]),
        )
        self.deadline = deadline
        self.cache: dict[frozenset, float] = {}
        self.calls = 0
        # predicted class on the full computation graph (not cached: orientation unknown yet)
        self.positive = self._prob(np.ones(self.m, dtype=np.float32)) >= float(detector.threshold)

    def _prob(self, weights: np.ndarray) -> float:
        if self.deadline is not None and time.monotonic() > self.deadline:
            raise ExplanationTimeout("explanation time budget exceeded")
        keep = weights > 0.5
        e = self.edges
        emask = keep[e[0]] & keep[e[1]] if e.shape[1] else np.zeros(0, bool)
        g = replace(self.base, edge_index=e[:, emask],
                    node_features=(self.x * weights[:, None]).astype(np.float32))
        self.calls += 1
        p = float(np.asarray(self.detector.score_graph(g))[self.target])
        if not math.isfinite(p):
            raise ValueError("detector returned a non-finite score")
        return min(max(p, 0.0), 1.0)

    def value_of_weights(self, weights: np.ndarray) -> float:
        p = self._prob(weights)
        return p if self.positive else 1.0 - p

    def prefetch(self, sets) -> None:
        """Score many node sets with few detector calls.

        Up to ``batch_size`` masked copies of the computation graph are stacked
        into one disjoint-union graph and scored by a single ``score_graph``
        call. Disjoint components never exchange messages, so for a
        message-passing detector this equals scoring them one by one.
        ``batch_size=1`` disables it for detectors that look at the whole graph.
        """
        todo = list(dict.fromkeys(s for s in sets if s not in self.cache))
        if self.batch_size == 1:
            for s in todo:
                self.value(s)
            return
        e = self.edges
        for start in range(0, len(todo), self.batch_size):
            if self.deadline is not None and time.monotonic() > self.deadline:
                raise ExplanationTimeout("explanation time budget exceeded")
            chunk = todo[start:start + self.batch_size]
            k, m = len(chunk), self.m
            keep = np.zeros((k, m), dtype=bool)
            for i, s in enumerate(chunk):
                if s:
                    keep[i, list(s)] = True
            if e.shape[1]:
                si, ej = np.nonzero(keep[:, e[0]] & keep[:, e[1]])
                edges = e[:, ej] + si * m
            else:
                edges = np.zeros((2, 0), np.int64)
            union = GraphArtifacts(
                edge_index=np.ascontiguousarray(edges, dtype=np.int64),
                node_features=(self.x[None, :, :] * keep[:, :, None]).reshape(k * m, -1)
                .astype(np.float32),
                time_step=np.tile(self.base.time_step, k),
                labels=np.tile(self.base.labels, k),
                node_ids=np.arange(k * m, dtype=np.int64),
                provenance=np.tile(self.base.provenance, k),
            )
            self.calls += 1
            p = np.asarray(self.detector.score_graph(union), dtype=np.float64)[np.arange(k) * m]
            if not np.isfinite(p).all():
                raise ValueError("detector returned a non-finite score")
            p = np.clip(p, 0.0, 1.0)
            for s, v in zip(chunk, p.tolist()):
                self.cache[s] = v if self.positive else 1.0 - v

    def value(self, kept: frozenset) -> float:
        if kept not in self.cache:
            w = np.zeros(self.m, dtype=np.float32)
            if kept:
                w[list(kept)] = 1.0
            self.cache[kept] = self.value_of_weights(w)
        return self.cache[kept]

    def finish(self, kept: frozenset, primary: bool) -> Explanation:
        full = self.value(frozenset(range(self.m)))
        without = self.value(frozenset(range(self.m)) - kept)
        return Explanation(
            subgraph=sorted(int(self.nodes[i]) for i in kept),
            fidelity=float(min(max(full - without, 0.0), 1.0)),
            sparsity=float(1.0 - len(kept) / self.m),
            used_primary_explainer=primary,
        )


class _TreeNode:
    __slots__ = ("nodes", "children", "n", "w", "prior")

    def __init__(self, nodes: frozenset, prior: float) -> None:
        self.nodes = nodes
        self.children: list[_TreeNode] | None = None
        self.n = 0
        self.w = 0.0
        self.prior = prior


class SubgraphXExplainer:
    """Primary explainer: MCTS over Shapley-value estimates.

    Args:
        num_hops / max_comp_nodes: size of the computation graph.
        max_subgraph_size: MCTS stops pruning at this many nodes (N_min).
        rollouts, expand_atoms, c_puct: MCTS budget, branching, exploration.
        shapley_samples: Monte-Carlo coalitions per Shapley estimate.
        time_budget_s: past this, fall back to ``fallback``.
        fallback: explainer used on failure/timeout (default GNNExplainer baseline).
    """

    def __init__(
        self,
        num_hops: int = 2,
        max_comp_nodes: int = 40,
        max_subgraph_size: int = 6,
        rollouts: int = 20,
        expand_atoms: int = 8,
        shapley_samples: int = 10,
        c_puct: float = 10.0,
        time_budget_s: float = 60.0,
        seed: int = 42,
        fallback: "GnnExplainerBaseline | None" = None,
        batch_size: int = 64,
    ) -> None:
        self.batch_size = batch_size
        self.num_hops = num_hops
        self.max_comp_nodes = max_comp_nodes
        self.max_subgraph_size = max_subgraph_size
        self.rollouts = rollouts
        self.expand_atoms = expand_atoms
        self.shapley_samples = shapley_samples
        self.c_puct = c_puct
        self.time_budget_s = time_budget_s
        self.seed = seed
        self.fallback = fallback
        self.last_error: str | None = None
        self.last_calls = 0

    # ------------------------------------------------------------------ #
    def _shapley_many(self, mk: _Masker, sets: list, rng: np.random.Generator) -> list[float]:
        """Monte-Carlo Shapley value of each set, treated as one player.

        S's position in a random ordering of S + its neighbours is uniform, so
        the coalition before it is a uniform-length prefix of a random
        permutation; the estimate averages v(C u S) - v(C). All coalitions of
        all sets are scored together (batched).
        """
        plans = []
        for s in sets:
            others = np.array(sorted(set(range(mk.m)) - s), dtype=np.int64)
            if not len(others):
                plans.append([(s, None)])
                continue
            pairs = []
            for _ in range(self.shapley_samples):
                k = int(rng.integers(0, len(others) + 1))
                c = frozenset(rng.permutation(others)[:k].tolist())
                pairs.append((c | s, c))
            plans.append(pairs)
        mk.prefetch([x for pairs in plans for pair in pairs for x in pair if x is not None])
        return [
            mk.value(pairs[0][0]) if pairs[0][1] is None else
            float(np.mean([mk.value(a) - mk.value(b) for a, b in pairs]))
            for pairs in plans
        ]

    def _expand(self, mk: _Masker, node: _TreeNode, rng, seen: dict) -> None:
        members = node.nodes
        deg: dict[int, int] = {v: 0 for v in members}
        for a, b in mk.edges.T.tolist():
            if a in members and b in members and a != b:
                deg[a] += 1
                deg[b] += 1
        cands = sorted((v for v in members if v != mk.target), key=lambda v: (-deg[v], v))
        subs = list(dict.fromkeys(component_of(mk.edges, members - {v}, mk.target)
                                  for v in cands[: self.expand_atoms]))
        new = [s for s in subs if s not in seen]
        for s, prior in zip(new, self._shapley_many(mk, new, rng)):
            seen[s] = _TreeNode(s, prior)
        node.children = [seen[s] for s in subs]

    def _search(self, mk: _Masker) -> frozenset:
        rng = np.random.default_rng(self.seed)
        full = frozenset(range(mk.m))
        root = _TreeNode(full, self._shapley_many(mk, [full], rng)[0])
        seen = {full: root}
        for _ in range(self.rollouts):
            path, cur = [root], root
            while len(cur.nodes) > self.max_subgraph_size:
                if cur.children is None:
                    self._expand(mk, cur, rng, seen)
                if not cur.children:
                    break
                total = sum(c.n for c in cur.children)
                cur = max(cur.children, key=lambda c: (
                    (c.w / c.n if c.n else 0.0)
                    + self.c_puct * c.prior * math.sqrt(total) / (1 + c.n)))
                path.append(cur)
            reward = cur.prior
            for t in path:
                t.n += 1
                t.w += reward
        small = [t for t in seen.values() if len(t.nodes) <= self.max_subgraph_size]
        pool = small or list(seen.values())
        best = max(pool, key=lambda t: (t.prior, -len(t.nodes), sorted(t.nodes)))
        return best.nodes

    def explain(
        self, detector: DetectorInference, graph: GraphArtifacts, node_id: int
    ) -> Explanation:
        self.last_error = None
        deadline = time.monotonic() + self.time_budget_s
        try:
            mk = _Masker(detector, graph, int(node_id), self.num_hops,
                         self.max_comp_nodes, deadline, self.batch_size)
            kept = self._search(mk)
            self.last_calls = mk.calls
            mk.deadline = None  # the two fidelity calls may finish past the budget
            return mk.finish(kept, primary=True)
        except Exception as exc:  # noqa: BLE001 - any failure -> documented fallback
            self.last_error = f"{type(exc).__name__}: {exc}"
            fb = self.fallback or GnnExplainerBaseline(num_hops=self.num_hops,
                                                       max_comp_nodes=self.max_comp_nodes,
                                                       seed=self.seed)
            return replace(fb.explain(detector, graph, node_id), used_primary_explainer=False)


class GnnExplainerBaseline:
    """Lightweight baseline explainer (fallback).

    Learns a soft node mask ``m = sigmoid(theta)`` minimising
    ``-log value(m) + size_coef * mean(m) + ent_coef * mean(H(m))`` with SPSA,
    then keeps the ``top_k`` highest-mask nodes with ``m >= threshold`` (the
    target always) and returns the target's connected component of that set.
    The top-k cap mirrors how GNNExplainer masks are read out in practice and
    keeps the baseline as sparse as SubgraphX's ``max_subgraph_size``.
    """

    def __init__(
        self,
        num_hops: int = 2,
        max_comp_nodes: int = 40,
        epochs: int = 60,
        lr: float = 0.5,
        perturbation: float = 0.5,
        size_coef: float = 0.5,
        ent_coef: float = 0.1,
        threshold: float = 0.5,
        top_k: int = 6,
        seed: int = 42,
    ) -> None:
        self.top_k = top_k
        self.num_hops = num_hops
        self.max_comp_nodes = max_comp_nodes
        self.epochs = epochs
        self.lr = lr
        self.perturbation = perturbation
        self.size_coef = size_coef
        self.ent_coef = ent_coef
        self.threshold = threshold
        self.seed = seed

    def explain(
        self, detector: DetectorInference, graph: GraphArtifacts, node_id: int
    ) -> Explanation:
        mk = _Masker(detector, graph, int(node_id), self.num_hops, self.max_comp_nodes)
        rng = np.random.default_rng(self.seed)
        theta = np.full(mk.m, 1.0)

        def loss(th: np.ndarray) -> float:
            m = 1.0 / (1.0 + np.exp(-th))
            m[mk.target] = 1.0
            ent = -(m * np.log(m + 1e-8) + (1 - m) * np.log(1 - m + 1e-8))
            return (-math.log(mk.value_of_weights(m.astype(np.float32)) + 1e-8)
                    + self.size_coef * float(m.mean()) + self.ent_coef * float(ent.mean()))

        if mk.m > 1:
            for _ in range(self.epochs):
                delta = rng.choice((-1.0, 1.0), size=mk.m)
                g = (loss(theta + self.perturbation * delta)
                     - loss(theta - self.perturbation * delta)) / (2 * self.perturbation) * delta
                theta -= self.lr * g
        m = 1.0 / (1.0 + np.exp(-theta))
        m[mk.target] = np.inf  # always kept, ranked first
        ranked = [int(i) for i in np.argsort(-m, kind="stable") if m[i] >= self.threshold]
        chosen = frozenset(ranked[: max(1, self.top_k)]) | {mk.target}
        kept = component_of(mk.edges, chosen, mk.target)
        return mk.finish(kept, primary=False)
