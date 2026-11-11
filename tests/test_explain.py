"""Unit tests for explainability components (Member 5 implementation)."""
from __future__ import annotations

import math

import numpy as np

from bfp.contracts import Attribution, GraphArtifacts
from bfp.explain import (
    NO_PATH,
    ForensicReporterImpl,
    FundFlowTracerImpl,
    GnnExplainerBaseline,
    SubgraphXExplainer,
)


class _ConstDetector:
    model_id = "const"
    threshold = 0.5

    def score(self, node_ids):
        return np.full(len(list(node_ids)), 0.8, dtype=np.float64)

    def score_graph(self, graph):
        return np.full(int(graph.num_nodes), 0.8, dtype=np.float64)


def _chain_graph(n=6):
    ei = np.vstack([np.arange(n - 1), np.arange(1, n)]).astype(np.int64)
    return GraphArtifacts(
        edge_index=ei,
        node_features=np.random.default_rng(0).normal(size=(n, 4)).astype(np.float32),
        time_step=np.arange(n, dtype=np.int32),
        labels=np.array([0, 0, 0, 0, 0, 1], dtype=np.int8)[:n],
        node_ids=np.arange(n, dtype=np.int64),
        provenance=np.zeros(n, dtype=np.int8),
    )


def test_fund_flow_reaches_illicit_node():
    g = _chain_graph(6)
    paths = FundFlowTracerImpl(direction="out").trace(g, node_id=0, max_hops=5)
    assert paths and paths[0].nodes[0] == 0 and paths[0].nodes[-1] == 5


def test_fund_flow_no_path_within_hops():
    g = _chain_graph(6)
    tr = FundFlowTracerImpl(direction="out")
    assert tr.trace(g, node_id=0, max_hops=2) == []
    assert tr.last_status == NO_PATH


def test_subgraphx_returns_bounded_metrics():
    g = _chain_graph(6)
    expl = SubgraphXExplainer(time_budget_s=10).explain(_ConstDetector(), g, node_id=2)
    assert 0.0 <= expl.sparsity <= 1.0
    assert math.isfinite(expl.fidelity)
    assert 2 in expl.subgraph  # the target node is in its own explanation


def test_baseline_flags_non_primary():
    g = _chain_graph(6)
    expl = GnnExplainerBaseline().explain(_ConstDetector(), g, node_id=2)
    assert expl.used_primary_explainer is False


def test_report_verdict_and_sections():
    g = _chain_graph(6)
    flow = FundFlowTracerImpl().trace(g, 0, 5)
    expl = GnnExplainerBaseline().explain(_ConstDetector(), g, 0)
    attr = Attribution(actor=None, label="Locky", attack_techniques=["T1486"], wallets=[])
    rep = ForensicReporterImpl(risk_scores={0: 0.8}, threshold=0.5).render(0, attr, expl, flow)
    assert rep.verdict == "ILLICIT" and rep.risk_score == 0.8
    assert "Locky" in rep.narrative and "T1486" in rep.narrative
    assert "## Fund flow" in rep.narrative and "## Explanation" in rep.narrative


def test_report_unattributed_and_missing_sections():
    g = _chain_graph(6)
    attr = Attribution(actor=None, label=None, attack_techniques=[], wallets=[])
    rep = ForensicReporterImpl(risk_scores={4: 0.1}, threshold=0.5).render(4, attr, None, [])
    assert rep.verdict == "LICIT"
    assert "Unattributed" in rep.narrative
    assert "No path" in rep.narrative
    assert "unavailable" in rep.narrative.lower()
    assert rep.stix_bundle == {}
