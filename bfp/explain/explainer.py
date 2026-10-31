"""SubgraphX (primary) + GNNExplainer (baseline) explainers (Member 5).

SubgraphX returns a connected subgraph with fidelity, sparsity in [0,1]. On
failure or >60s budget, fall back to GNNExplainer and flag non-primary use.
See design Algorithm 5 and Requirements 9.1, 9.2.
"""
from __future__ import annotations

from bfp.contracts import DetectorInference, Explanation, GraphArtifacts


class SubgraphXExplainer:
    """Primary explainer: MCTS over Shapley-value estimates."""

    def explain(
        self, detector: DetectorInference, graph: GraphArtifacts, node_id: int
    ) -> Explanation:
        raise NotImplementedError("bfp.explain.explainer.SubgraphX - Member 5")


class GnnExplainerBaseline:
    """Lightweight baseline explainer (fallback)."""

    def explain(
        self, detector: DetectorInference, graph: GraphArtifacts, node_id: int
    ) -> Explanation:
        raise NotImplementedError("bfp.explain.explainer.GNNExplainer - Member 5")
