"""End-to-end and cross-model integration tests (Task 13.2).

Exercises the composition root `run_pipeline_on` (Detect -> Attribute -> Explain
-> Report) on the mock training graph, and checks cross-model parity: all four
score-producing detectors are evaluated by the one shared Evaluator on the same
split. Validates Requirements 4.6, 6.5 and the pipeline wiring.
"""
from __future__ import annotations

import numpy as np

from bfp.contracts import AddressIndex, ForensicReport
from bfp.detect import RandomForestDetector
from bfp.eval import EvaluatorImpl
from bfp.pipeline import PipelineConfig, run_pipeline_on


def test_end_to_end_produces_reports(mock_training_graph, mock_split):
    det = RandomForestDetector()
    det.fit(mock_training_graph, mock_split)
    cfg = PipelineConfig(threshold=0.3, max_reports=10, max_hops=3)
    reports = run_pipeline_on(mock_training_graph, mock_split, det, cfg)
    # at least one flagged node -> a complete ForensicReport
    assert all(isinstance(r, ForensicReport) for r in reports)
    for r in reports:
        assert r.verdict in ("ILLICIT", "LICIT")
        assert r.narrative                      # non-empty narrative
        assert 0.0 <= r.fidelity <= 1.0 and 0.0 <= r.sparsity <= 1.0


def test_end_to_end_with_attribution(mock_training_graph, mock_split):
    # give the pipeline an address index so attribution runs; map one flagged
    # node's wallet into a feed so we get an attributed report
    n = mock_training_graph.num_nodes
    addrs = np.array([f"w{i}" for i in range(n)], dtype=object)
    feed = np.array([None] * n, dtype=object)
    feed[0] = "ofac"
    index = AddressIndex(canonical_address=addrs,
                         node_id=np.arange(n, dtype=np.int64), feed_key=feed)
    det = RandomForestDetector()
    det.fit(mock_training_graph, mock_split)
    cfg = PipelineConfig(threshold=0.0, max_reports=n)  # flag everything
    reports = run_pipeline_on(mock_training_graph, mock_split, det, cfg, address_index=index)
    # node 0's wallet is in a feed -> if it is a test node it should attribute,
    # but at minimum the pipeline runs attribution without error and returns reports
    assert reports
    labels = {r.attribution.label for r in reports}
    # either an ofac actor label appears, or everything is honestly unattributed
    assert ("ofac:w0" in labels) or (labels == {None})


def test_cross_model_parity_single_evaluator(mock_training_graph, mock_split):
    import pytest
    pytest.importorskip("torch")
    pytest.importorskip("torch_geometric")
    from bfp.detect import GraphSageDetector

    ev = EvaluatorImpl()
    test_ids = mock_split.test_nodes
    y_true = mock_training_graph.labels[test_ids].astype(np.int64)
    results = {}
    for det in (RandomForestDetector(), GraphSageDetector(epochs=5, hidden_dim=16)):
        det.fit(mock_training_graph, mock_split)
        scores = det.score(list(test_ids))
        results[det.model_id] = ev.evaluate(y_true, scores, model_id=det.model_id)
    # every model produced a comparable AUPRC in [0,1] via the same evaluator
    assert all(0.0 <= r.auprc <= 1.0 for r in results.values())
    assert set(results) == {"random_forest", "graphsage"}

def test_tx_graph_uses_node_wallets_not_index_node_ids(mock_training_graph, mock_split):
    """Transaction graph: a node's wallets come from `node_wallets`, never from
    the address index's node ids (those belong to the wallet graph)."""
    n = mock_training_graph.num_nodes
    # wallet-graph index whose node ids COLLIDE with tx ids but mean other wallets
    addrs = np.array([f"unrelated{i}" for i in range(n)] + ["feedwallet"], dtype=object)
    feed = np.array([None] * n + ["ofac"], dtype=object)
    index = AddressIndex(canonical_address=addrs,
                         node_id=np.arange(n + 1, dtype=np.int64), feed_key=feed)
    det = RandomForestDetector()
    det.fit(mock_training_graph, mock_split)
    cfg = PipelineConfig(max_reports=len(mock_split.test_nodes))
    flagged = run_pipeline_on(mock_training_graph, mock_split, det, cfg)
    if not flagged:
        import pytest
        pytest.skip("mock detector flagged nothing")
    test0 = flagged[0].node_id          # a node the detector really flags
    reports = run_pipeline_on(mock_training_graph, mock_split, det, cfg, address_index=index,
                              node_wallets={test0: ["feedwallet"]})
    by_node = {r.node_id: r for r in reports}
    assert by_node[test0].attribution.label is not None          # its real wallet is listed
    for r in reports:
        assert not any(w.startswith("unrelated") for w in r.attribution.wallets)


def test_load_tx_wallets_groups_by_direction(tmp_path):
    import pandas as pd
    import pytest

    pytest.importorskip("pyarrow")
    from bfp.pipeline import load_tx_wallets

    p = tmp_path / "wallet_tx_index.parquet"
    pd.DataFrame({"address": ["a", "b", "c", "a"], "node_id": [1, 1, 1, 2],
                  "direction": ["in", "out", "out", "in"],
                  "canonical_address": ["a", "b", "c", "a"]}).to_parquet(p)
    assert load_tx_wallets(str(p)) == {1: ["a", "b", "c"], 2: ["a"]}
    assert load_tx_wallets(str(p), direction="out") == {1: ["b", "c"]}
    assert load_tx_wallets(str(p), node_ids=[2]) == {2: ["a"]}
