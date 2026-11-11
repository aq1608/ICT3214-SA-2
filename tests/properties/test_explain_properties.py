"""Property-based tests for bfp.explain (Member 5).

Property 10 - explanation adds no detection latency: enqueue returns within
              5 ms and never waits on the explainer, a full queue rejects
              instead of blocking, and detection scores are unchanged.
Plus the fund-flow, explainer and report contracts (Requirements 9.1-9.7).
"""
from __future__ import annotations

import math
import threading
import time

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from bfp.attribute import StixExporterImpl
from bfp.contracts import (
    ActorCluster,
    Attribution,
    Explanation,
    GraphArtifacts,
    Path,
    Provenance,
)
from bfp.explain import (
    NO_PATH,
    ExplanationQueue,
    ForensicReporterImpl,
    FundFlowTracerImpl,
    GnnExplainerBaseline,
    SubgraphXExplainer,
    report_to_dict,
    save_report,
)
from bfp.explain._graph import is_connected


def make_graph(n, edges, labels=None, features=None) -> GraphArtifacts:
    e = np.array(edges, dtype=np.int64).reshape(-1, 2).T if len(edges) else np.zeros((2, 0), np.int64)
    x = features if features is not None else np.zeros((n, 4), np.float32)
    lab = np.array(labels if labels is not None else [0] * n, dtype=np.int8)
    return GraphArtifacts(e, np.asarray(x, np.float32), np.ones(n, np.int32), lab,
                          np.arange(n, dtype=np.int64), np.full(n, int(Provenance.REAL), np.int8))


class MockGNN:
    """One round of mean aggregation over in-neighbours, then a sigmoid."""

    model_id = "mock-gnn"
    threshold = 0.5

    def __init__(self, graph: GraphArtifacts | None = None) -> None:
        self.graph = graph

    def score_graph(self, graph: GraphArtifacts) -> np.ndarray:
        h = graph.node_features.sum(axis=1).astype(np.float64)
        agg = np.zeros(graph.num_nodes)
        deg = np.zeros(graph.num_nodes)
        if graph.num_edges:
            np.add.at(agg, graph.edge_index[1], h[graph.edge_index[0]])
            np.add.at(deg, graph.edge_index[1], 1.0)
        z = h + agg / np.maximum(deg, 1.0) - 1.0
        return 1.0 / (1.0 + np.exp(-z))

    def score(self, node_ids):
        return self.score_graph(self.graph)[np.asarray(node_ids, dtype=np.int64)]


@st.composite
def graphs(draw, min_nodes=2, max_nodes=25):
    n = draw(st.integers(min_nodes, max_nodes))
    edges = draw(st.lists(st.tuples(st.integers(0, n - 1), st.integers(0, n - 1))
                          .filter(lambda e: e[0] != e[1]), max_size=3 * n))
    labels = draw(st.lists(st.sampled_from([-1, 0, 1]), min_size=n, max_size=n))
    feats = draw(st.lists(st.floats(-2, 2, allow_nan=False, width=32), min_size=n * 4, max_size=n * 4))
    return make_graph(n, edges, labels, np.array(feats, np.float32).reshape(n, 4))


# --------------------------------------------------------------------------- #
# Property 10 - explanation adds no detection latency
# --------------------------------------------------------------------------- #
def test_enqueue_is_fast_and_never_waits_for_the_explainer():
    release = threading.Event()

    def slow_handler(node_id):
        release.wait(5)  # an explanation that takes "forever"
        return node_id

    q = ExplanationQueue(capacity=10000, handler=slow_handler)
    q.start()
    try:
        times = []
        for i in range(2000):
            t0 = time.perf_counter()
            assert q.enqueue(i)
            times.append(time.perf_counter() - t0)
        assert max(times) < 0.005, f"slowest enqueue {max(times) * 1e3:.2f} ms"
        assert not q.results  # nothing was waited on
    finally:
        release.set()
        q.stop()
    assert len(q.results) == 2000


def test_full_queue_rejects_instead_of_blocking():
    q = ExplanationQueue(capacity=10)
    assert all(q.enqueue(i) for i in range(10))
    t0 = time.perf_counter()
    assert q.enqueue(99) is False
    assert time.perf_counter() - t0 < 0.005
    assert q.rejected == 1 and len(q) == 10


def test_default_capacity_is_10000():
    q = ExplanationQueue()
    assert q.capacity == 10000
    assert all(q.enqueue(i) for i in range(10000))
    assert not q.enqueue(10000)


@settings(max_examples=20, deadline=None)
@given(graphs(min_nodes=3, max_nodes=15))
def test_detection_scores_unchanged_while_explaining(graph):
    det = MockGNN(graph)
    before = det.score_graph(graph).copy()
    explainer = SubgraphXExplainer(rollouts=3, shapley_samples=3)
    q = ExplanationQueue(handler=lambda n: explainer.explain(det, graph, n))
    q.start()
    try:
        for n in range(graph.num_nodes):
            q.enqueue(n)
            np.testing.assert_array_equal(det.score_graph(graph), before)
        q.join()
    finally:
        q.stop()
    np.testing.assert_array_equal(det.score_graph(graph), before)
    assert len(q.results) + len(q.errors) == graph.num_nodes


def test_handler_errors_are_recorded_not_raised():
    def boom(node_id):
        raise RuntimeError("explainer crashed")

    q = ExplanationQueue(handler=boom)
    for i in range(3):
        q.enqueue(i)
    q.run_worker()  # drains, does not raise
    assert set(q.errors) == {0, 1, 2} and not q.results


def test_process_executor_runs_handler_off_process():
    q = ExplanationQueue(handler=abs, executor="process")
    for i in (-1, -2, -3):
        q.enqueue(i)
    q.run_worker()
    q.stop()
    assert q.results == {-1: 1, -2: 2, -3: 3}


# --------------------------------------------------------------------------- #
# fund flow
# --------------------------------------------------------------------------- #
@settings(max_examples=150, deadline=None)
@given(graphs(), st.integers(1, 5), st.data())
def test_paths_are_real_short_and_end_at_targets(graph, hops, data):
    node = data.draw(st.integers(0, graph.num_nodes - 1))
    tracer = FundFlowTracerImpl(max_paths=1000)
    paths = tracer.trace(graph, node, max_hops=hops)
    edges = set(map(tuple, graph.edge_index.T.tolist()))
    for p in paths:
        nodes = p.nodes
        assert 2 <= len(nodes) <= hops + 1
        assert len(set(nodes)) == len(nodes), "paths are simple"
        assert all((a, b) in edges for a, b in zip(nodes, nodes[1:])), "every hop is a real edge"
        assert node in (nodes[0], nodes[-1])
        other = nodes[-1] if nodes[0] == node else nodes[0]
        assert graph.labels[other] == 1
    if paths:
        assert tracer.last_status == "ok"
    else:
        assert tracer.last_status == NO_PATH and tracer.last_reason


def test_trace_follows_money_direction():
    # 0 -> 1 -> 2(illicit) ; 3(illicit) -> 0
    g = make_graph(4, [(0, 1), (1, 2), (3, 0)], labels=[0, 0, 1, 1])
    paths = FundFlowTracerImpl().trace(g, 0, max_hops=5)
    assert [p.nodes for p in paths] == [[3, 0], [0, 1, 2]]
    assert FundFlowTracerImpl().trace(g, 0, max_hops=1) == [Path([3, 0])]
    assert FundFlowTracerImpl(direction="out").trace(g, 0, max_hops=1) == []


def test_no_path_is_explicit():
    tracer = FundFlowTracerImpl()
    assert tracer.trace(make_graph(3, [(0, 1)], labels=[0, 0, 1]), 0) == []
    assert tracer.last_status == NO_PATH


def test_extra_targets():
    g = make_graph(3, [(0, 1), (1, 2)])
    assert FundFlowTracerImpl(targets=[2]).trace(g, 0) == [Path([0, 1, 2])]


# --------------------------------------------------------------------------- #
# explainers
# --------------------------------------------------------------------------- #
@settings(max_examples=40, deadline=None)
@given(graphs(min_nodes=2, max_nodes=20), st.data())
def test_subgraphx_returns_connected_subgraph_with_bounded_scores(graph, data):
    node = data.draw(st.integers(0, graph.num_nodes - 1))
    exp = SubgraphXExplainer(rollouts=5, shapley_samples=4).explain(MockGNN(), graph, node)
    assert exp.used_primary_explainer
    assert node in exp.subgraph
    assert is_connected(graph, exp.subgraph)
    assert 0.0 <= exp.fidelity <= 1.0 and 0.0 <= exp.sparsity <= 1.0


@settings(max_examples=30, deadline=None)
@given(graphs(min_nodes=2, max_nodes=20), st.data())
def test_gnnexplainer_baseline_contract(graph, data):
    node = data.draw(st.integers(0, graph.num_nodes - 1))
    exp = GnnExplainerBaseline(epochs=10).explain(MockGNN(), graph, node)
    assert not exp.used_primary_explainer
    assert node in exp.subgraph and is_connected(graph, exp.subgraph)
    assert 0.0 <= exp.fidelity <= 1.0 and 0.0 <= exp.sparsity <= 1.0


@settings(max_examples=25, deadline=None)
@given(graphs(min_nodes=2, max_nodes=20), st.data())
def test_batched_scoring_matches_one_by_one(graph, data):
    node = data.draw(st.integers(0, graph.num_nodes - 1))
    batched = SubgraphXExplainer(rollouts=5, shapley_samples=4, batch_size=64)
    single = SubgraphXExplainer(rollouts=5, shapley_samples=4, batch_size=1)
    a, b = batched.explain(MockGNN(), graph, node), single.explain(MockGNN(), graph, node)
    assert a.subgraph == b.subgraph
    assert a.fidelity == pytest.approx(b.fidelity, abs=1e-6)
    assert batched.last_calls <= single.last_calls


def test_subgraphx_finds_the_neighbour_that_drives_the_score():
    # node 0 is flagged only because of node 1's large features; 2..5 are noise
    x = np.zeros((6, 4), np.float32)
    x[1] = 3.0
    g = make_graph(6, [(1, 0), (2, 0), (3, 0), (4, 0), (5, 0)], features=x)
    exp = SubgraphXExplainer(max_subgraph_size=2, rollouts=20).explain(MockGNN(), g, 0)
    assert exp.used_primary_explainer and exp.subgraph == [0, 1]
    assert exp.fidelity > 0.3 and exp.sparsity == pytest.approx(1 - 2 / 6)


class _SlowDetector(MockGNN):
    def score_graph(self, graph):
        time.sleep(0.02)
        return super().score_graph(graph)


def test_failure_falls_back_to_baseline_and_is_flagged():
    g = make_graph(4, [(1, 0), (2, 0), (3, 1)], features=np.ones((4, 4), np.float32))

    class FlakyOnce(MockGNN):
        """SubgraphX's first search call fails; the fallback gets a working model."""
        failed = False

        def score_graph(self, graph):
            if graph.num_nodes and not FlakyOnce.failed and graph.node_features.sum() == 0:
                FlakyOnce.failed = True
                raise RuntimeError("model crashed")
            return super().score_graph(graph)

    sx = SubgraphXExplainer()
    exp = sx.explain(FlakyOnce(), g, 0)
    assert not exp.used_primary_explainer and "model crashed" in sx.last_error
    assert 0 in exp.subgraph


def test_time_budget_falls_back_to_baseline():
    g = make_graph(8, [(i, 0) for i in range(1, 8)], features=np.ones((8, 4), np.float32))
    sx = SubgraphXExplainer(time_budget_s=0.05, fallback=GnnExplainerBaseline(epochs=2))
    t0 = time.perf_counter()
    exp = sx.explain(_SlowDetector(), g, 0)
    assert not exp.used_primary_explainer and "ExplanationTimeout" in sx.last_error
    assert time.perf_counter() - t0 < 5


# --------------------------------------------------------------------------- #
# forensic report
# --------------------------------------------------------------------------- #
ACTOR = ActorCluster("actor-1", "Locky", ["1AAAAAAAAAAAAAAAAAAAAAAAAAA"], ["T1486", "T1657"])


@settings(max_examples=100, deadline=None)
@given(st.floats(0, 1), st.floats(0.01, 0.99))
def test_verdict_follows_threshold(risk, threshold):
    rep = ForensicReporterImpl(risk_scores={7: risk}, threshold=threshold).render(
        7, Attribution(None, None), None, [])
    assert rep.verdict == ("ILLICIT" if risk >= threshold else "LICIT")
    assert rep.risk_score == risk


def test_full_report_has_every_section():
    reporter = ForensicReporterImpl(risk_scores={3: 0.93}, threshold=0.5,
                                    stix_exporter=StixExporterImpl("2024-01-01T00:00:00.000Z"))
    att = Attribution(ACTOR, "Locky", ["T1486", "T1657"], ACTOR.wallets)
    exp = Explanation([1, 3], 0.4, 0.8, True)
    rep = reporter.render(3, att, exp, [Path([1, 3]), Path([3, 4, 5])])
    assert rep.verdict == "ILLICIT" and rep.stix_bundle["type"] == "bundle"
    for needle in ("Locky", "T1486", rep.stix_bundle["id"], "1 -> 3", "SubgraphX", "Fidelity 0.400"):
        assert needle in rep.narrative
    assert rep.fidelity == 0.4 and rep.explanation_subgraph == [1, 3]


def test_unavailable_sections_are_explicit_and_rest_renders(tmp_path):
    reporter = ForensicReporterImpl(detector=MockGNN(make_graph(2, [])))
    rep = reporter.render(0, Attribution(None, None), None, [])
    assert rep.stix_bundle == {} and math.isnan(rep.fidelity)
    text = rep.narrative
    assert "Unattributed" in text and "No technique mapped" in text
    assert "unavailable" in text and "No path" in text
    paths = save_report(rep, str(tmp_path))
    assert set(paths) == {"json", "md"}
    assert report_to_dict(rep)["fidelity"] is None


def test_failed_stix_export_is_reported_not_kept():
    class Broken:
        def export(self, actor, wallets):
            raise ValueError("bad bundle")

    rep = ForensicReporterImpl(risk_scores={0: 0.9}, stix_exporter=Broken()).render(
        0, Attribution(ACTOR, "Locky", [], ACTOR.wallets), None, [])
    assert rep.stix_bundle == {} and "export failed" in rep.narrative


def test_report_requires_a_risk_score():
    with pytest.raises(ValueError):
        ForensicReporterImpl().render(0, Attribution(None, None), None, [])
