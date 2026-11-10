"""Unit tests for the Member 4 strict-inductive GNN detectors.

Covers the scoring contract plus the two properties Member 5's explainers rely
on: ``score_graph`` runs the model on the graph it is given, and disjoint
components are scored independently. Also checks that training never sees
test-period data. Skipped when torch / torch-geometric are not installed.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("torch_geometric")

from bfp.contracts import GraphArtifacts
from bfp.detect import (
    SubgraphContrastiveDetector,
    TemporalGnnDetector,
    WalletGraphSageDetector,
)

FACTORIES = {
    "temporal_gnn": lambda: TemporalGnnDetector(hidden_dim=16, heads=2, epochs=5, seed=42),
    "subgraph_contrastive": lambda: SubgraphContrastiveDetector(hidden_dim=16, epochs=5, seed=42),
    "wallet_graphsage": lambda: WalletGraphSageDetector(hidden_dim=16, epochs=5, seed=42),
}


@pytest.fixture(params=sorted(FACTORIES))
def fitted(request, mock_training_graph, mock_split):
    det = FACTORIES[request.param]()
    det.fit(mock_training_graph, mock_split)
    return det


def test_score_contract(fitted, mock_split):
    ids = list(mock_split.test_nodes)
    scores = fitted.score(ids)
    assert scores.shape == (len(ids),)
    assert np.isfinite(scores).all()
    assert scores.min() >= 0.0 and scores.max() <= 1.0
    assert 0.0 <= fitted.threshold <= 1.0


def test_score_graph_on_fit_graph_matches_score(fitted, mock_training_graph):
    full = fitted.score_graph(mock_training_graph)
    assert full.shape == (mock_training_graph.num_nodes,)
    assert np.allclose(full, fitted.score(range(mock_training_graph.num_nodes)), atol=1e-6)


def test_score_graph_uses_the_given_graph(fitted, mock_training_graph):
    """Masking features (as explainers do) must change the scores."""
    masked = replace(mock_training_graph,
                     node_features=np.zeros_like(mock_training_graph.node_features))
    assert not np.allclose(fitted.score_graph(masked), fitted.score_graph(mock_training_graph))


def test_disjoint_union_scores_components_independently(fitted, mock_training_graph):
    """Member 5 batches masked copies as one disjoint-union graph."""
    g = mock_training_graph
    n = g.num_nodes
    union = GraphArtifacts(
        edge_index=np.hstack([g.edge_index, g.edge_index + n]),
        node_features=np.vstack([g.node_features, g.node_features * 0.5]).astype(np.float32),
        time_step=np.tile(g.time_step, 2),
        labels=np.tile(g.labels, 2),
        node_ids=np.arange(2 * n, dtype=np.int64),
        provenance=np.tile(g.provenance, 2),
    )
    half = replace(g, node_features=(g.node_features * 0.5).astype(np.float32))
    both = fitted.score_graph(union)
    assert np.allclose(both[:n], fitted.score_graph(g), atol=1e-5)
    assert np.allclose(both[n:], fitted.score_graph(half), atol=1e-5)


def test_training_never_sees_test_period(mock_training_graph, mock_split):
    """Changing test-period features and edges must not change the trained model."""
    g = mock_training_graph
    test_period = g.time_step > g.time_step[mock_split.val_nodes].max()
    rng = np.random.default_rng(0)
    feats = g.node_features.copy()
    feats[test_period] = rng.normal(size=(int(test_period.sum()), feats.shape[1]))
    extra = np.flatnonzero(test_period)[:10]
    tampered = replace(g, node_features=feats.astype(np.float32),
                       edge_index=np.hstack([g.edge_index, np.vstack([extra, extra[::-1]])]))
    for make in FACTORIES.values():
        a, b = make(), make()
        a.fit(g, mock_split)
        b.fit(tampered, mock_split)
        assert np.allclose(a.score_graph(g), b.score_graph(g), atol=1e-5)
        assert a.threshold == pytest.approx(b.threshold)


def test_score_does_not_mutate_graph(fitted, mock_training_graph):
    feats = mock_training_graph.node_features.copy()
    edges = mock_training_graph.edge_index.copy()
    fitted.score_graph(mock_training_graph)
    assert np.array_equal(mock_training_graph.node_features, feats)
    assert np.array_equal(mock_training_graph.edge_index, edges)


def test_unknown_node_id_rejected(fitted, mock_training_graph):
    with pytest.raises(KeyError):
        fitted.score([mock_training_graph.num_nodes + 3])


def test_score_before_fit_raises():
    for make in FACTORIES.values():
        det = make()
        with pytest.raises(RuntimeError):
            det.score([0])


def test_deterministic_under_fixed_seed(mock_training_graph, mock_split):
    for make in FACTORIES.values():
        a, b = make(), make()
        a.fit(mock_training_graph, mock_split)
        b.fit(mock_training_graph, mock_split)
        ids = list(mock_split.test_nodes)
        assert np.allclose(a.score(ids), b.score(ids), atol=1e-5)


def test_save_load_round_trip(fitted, mock_training_graph, mock_split, tmp_path):
    ids = list(mock_split.test_nodes)
    path = str(tmp_path / f"{fitted.model_id}.pkl")
    fitted.save(path)
    restored = type(fitted).load(path)
    assert restored.model_id == fitted.model_id
    assert restored.threshold == pytest.approx(fitted.threshold)
    assert np.allclose(restored.score(ids), fitted.score(ids), atol=1e-6)
    assert np.allclose(restored.score_graph(mock_training_graph),
                       fitted.score_graph(mock_training_graph), atol=1e-6)
