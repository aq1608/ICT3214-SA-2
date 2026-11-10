"""Unit tests for explainability components (Member 5)."""
from __future__ import annotations

import numpy as np

from bfp.contracts import Attribution, GraphArtifacts, Provenance
from bfp.explain import FundFlowTracerImpl, ForensicReporterImpl
from bfp.explain.explainer import GnnExplainerBaseline, explain_with_fallback


class _ConstDetector:
    model_id = "const"
    threshold = 0.5

    def score(self, node_ids):
        return np.full(len(list(node_ids)), 0.8, dtype=np.float64)


def _chain_graph(n=6):
    ei = np.vstack([np.arange(n - 1), np.arange(1, n)]).astype(np.int64)
    return GraphArtifacts(
        edge_index=ei,
        node_features=np.random.default_rng(0).normal(size=(n, 4)).astype(np.float32),
        time_step=np.arange(n, dtype=np.int32),
        labels=np.array([1, 0, 1, 0, 1, 0], dtype=np.int8)[:n],
        node_ids=np.arange(n, dtype=np.int64),
        provenance=np.zeros(n, dtype=np.int8),
    )


def test_fund_flow_traces_chain():
    g = _chain_graph(6)
    tr = FundFlowTracerImpl()
    paths = tr.trace(g, node_id=0, max_hops=5)
    assert paths and paths[0].nodes[0] == 0
    assert tr.last_no_path is False


def test_fund_flow_no_path():
    g = _chain_graph(6)
    tr = FundFlowTracerImpl()
    paths = tr.trace(g, node_id=5, max_hops=5)  # last node: no outgoing edge
    assert paths == [] and tr.last_no_path is True


def test_explainer_returns_bounded_metrics():
    g = _chain_graph(6)
    expl = explain_with_fallback(_ConstDetector(), g, node_id=2)
    assert 0.0 <= expl.fidelity <= 1.0
    assert 0.0 <= expl.sparsity <= 1.0
    assert 2 in expl.subgraph  # the target node is in its own explanation


def test_baseline_flags_non_primary():
    g = _chain_graph(6)
    expl = GnnExplainerBaseline().explain(_ConstDetector(), g, node_id=2)
    assert expl.used_primary_explainer is False


def test_report_verdict_and_sections():
    g = _chain_graph(6)
    flow = FundFlowTracerImpl().trace(g, 0, 5)
    expl = explain_with_fallback(_ConstDetector(), g, 0)
    attr = Attribution(actor=None, label="ofac:k", attack_techniques=["T1657"], wallets=["1aaa"])
    rep = ForensicReporterImpl().render(0, attr, expl, flow,
                                        risk_score=0.8, threshold=0.5,
                                        stix_bundle={"id": "bundle--x"})
    assert rep.verdict == "ILLICIT"
    assert "ofac:k" in rep.narrative
    assert "T1657" in rep.narrative
    assert "bundle--x" in rep.narrative


def test_report_unattributed_and_missing_sections():
    g = _chain_graph(6)
    attr = Attribution(actor=None, label=None, attack_techniques=[], wallets=[])
    # no flow, no stix bundle -> sections render explicit indications, still complete
    rep = ForensicReporterImpl().render(5, attr, None, [], risk_score=0.1, threshold=0.5)
    assert rep.verdict == "LICIT"
    assert "UNATTRIBUTED" in rep.narrative
    assert "no path found" in rep.narrative
    assert "unavailable" in rep.narrative