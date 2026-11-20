"""Property-based tests for bfp.detect (Members 3 & 4).

Property 8 - score range & purity: for ANY graph a fitted detector is asked to
score via ``score_graph`` (any size, features, edges), it returns exactly one
finite score per node, each in [0, 1], and never mutates the input graph.

Detectors are fitted once on the mock graph; hypothesis then generates the
graphs to score (this is what explainers and the streaming scorer do).
"""
from __future__ import annotations

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

pytest.importorskip("torch")
pytest.importorskip("torch_geometric")

from bfp.contracts import GraphArtifacts, Provenance
from bfp.detect import (
    GatV2Detector,
    GcnDetector,
    GraphSageDetector,
    RandomForestDetector,
    SubgraphContrastiveDetector,
    TemporalGnnDetector,
    TunedRandomForestDetector,
    WalletGraphSageDetector,
)

FACTORIES = {
    "random_forest": lambda: RandomForestDetector(),
    "graphsage": lambda: GraphSageDetector(hidden_dim=16, epochs=5),
    "temporal_gnn": lambda: TemporalGnnDetector(hidden_dim=16, heads=2, epochs=5),
    "subgraph_contrastive": lambda: SubgraphContrastiveDetector(hidden_dim=16, epochs=5),
    "wallet_graphsage": lambda: WalletGraphSageDetector(hidden_dim=16, epochs=5),
    "gcn": lambda: GcnDetector(hidden_dim=16, epochs=5, grad_clip=2.0, lr_schedule=True),
    "gat": lambda: GatV2Detector(hidden_dim=16, heads=2, epochs=5),
    "gat_rolling": lambda: GatV2Detector(hidden_dim=16, heads=2, window=1, window_epochs=3),
    "random_forest_tuned": lambda: TunedRandomForestDetector(
        grid={"trees": [(10, None)], "recency_half_life": [None, 2.0]}),
}

_FITTED: dict = {}


def _fitted(name, graph, split):
    if name not in _FITTED:
        det = FACTORIES[name]()
        det.fit(graph, split)
        _FITTED[name] = det
    return _FITTED[name]


@st.composite
def graphs(draw, num_features: int = 10):
    n = draw(st.integers(min_value=1, max_value=40))
    feats = draw(st.lists(st.floats(-1e3, 1e3, allow_nan=False, width=32),
                          min_size=n * num_features, max_size=n * num_features))
    m = draw(st.integers(min_value=0, max_value=3 * n))
    src = draw(st.lists(st.integers(0, n - 1), min_size=m, max_size=m))
    dst = draw(st.lists(st.integers(0, n - 1), min_size=m, max_size=m))
    ts = draw(st.lists(st.integers(1, 49), min_size=n, max_size=n))
    return GraphArtifacts(
        edge_index=np.array([src, dst], dtype=np.int64).reshape(2, m),
        node_features=np.array(feats, dtype=np.float32).reshape(n, num_features),
        time_step=np.array(ts, dtype=np.int32),
        labels=np.full((n,), -1, dtype=np.int8),
        node_ids=np.arange(n, dtype=np.int64),
        provenance=np.full((n,), int(Provenance.REAL), dtype=np.int8),
    )


@pytest.mark.parametrize("name", sorted(FACTORIES))
def test_property8_score_range_and_purity(name, mock_training_graph, mock_split):
    det = _fitted(name, mock_training_graph, mock_split)

    @settings(max_examples=40, deadline=None,
              suppress_health_check=[HealthCheck.function_scoped_fixture])
    @given(g=graphs(num_features=mock_training_graph.node_features.shape[1]))
    def check(g):
        before = {k: getattr(g, k).copy() for k in
                  ("edge_index", "node_features", "time_step", "labels")}
        scores = det.score_graph(g)
        assert scores.shape == (g.num_nodes,)
        assert np.isfinite(scores).all()
        assert scores.min() >= 0.0 and scores.max() <= 1.0
        for k, v in before.items():
            assert np.array_equal(getattr(g, k), v), f"score_graph mutated {k}"

    check()
