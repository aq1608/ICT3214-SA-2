"""Unit tests for Member 3 GraphSageDetector.

Skipped automatically when torch / torch-geometric are not installed (the
`[graphml]` extra), so the suite stays green for teammates and CI that only
install `[dev]`. Install locally with:
    pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cpu
    pip install torch-geometric==2.8.1
"""
from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("torch_geometric")

from bfp.detect import GraphSageDetector


def _fast() -> GraphSageDetector:
    # Small/fast config so tests run quickly.
    return GraphSageDetector(hidden_dim=16, num_layers=2, epochs=5, seed=42)


def test_score_contract_range_and_length(mock_training_graph, mock_split):
    det = _fast()
    det.fit(mock_training_graph, mock_split)
    ids = list(mock_split.test_nodes)
    scores = det.score(ids)
    assert scores.shape[0] == len(ids)
    assert np.isfinite(scores).all()
    assert scores.min() >= 0.0 and scores.max() <= 1.0


def test_score_does_not_mutate_graph(mock_training_graph, mock_split):
    det = _fast()
    det.fit(mock_training_graph, mock_split)
    feat_before = mock_training_graph.node_features.copy()
    edge_before = mock_training_graph.edge_index.copy()
    det.score(list(mock_split.test_nodes))
    assert np.array_equal(mock_training_graph.node_features, feat_before)
    assert np.array_equal(mock_training_graph.edge_index, edge_before)


def test_score_graph_covers_all_nodes(mock_training_graph, mock_split):
    det = _fast()
    det.fit(mock_training_graph, mock_split)
    scores = det.score_graph(mock_training_graph)
    assert scores.shape[0] == mock_training_graph.num_nodes


def test_unknown_node_id_rejected(mock_training_graph, mock_split):
    det = _fast()
    det.fit(mock_training_graph, mock_split)
    with pytest.raises(KeyError):
        det.score([mock_training_graph.num_nodes + 3])


def test_score_before_fit_raises():
    det = _fast()
    with pytest.raises(RuntimeError):
        det.score([0])


def test_deterministic_under_fixed_seed(mock_training_graph, mock_split):
    a = _fast(); a.fit(mock_training_graph, mock_split)
    b = _fast(); b.fit(mock_training_graph, mock_split)
    ids = list(mock_split.test_nodes)
    assert np.allclose(a.score(ids), b.score(ids), atol=1e-5)


def test_save_load_round_trip(mock_training_graph, mock_split, tmp_path):
    det = _fast()
    det.fit(mock_training_graph, mock_split)
    ids = list(mock_split.test_nodes)
    expected = det.score(ids)
    path = str(tmp_path / "graphsage.pkl")
    det.save(path)
    restored = GraphSageDetector.load(path)
    assert np.allclose(restored.score(ids), expected, atol=1e-6)


def test_empty_input_returns_empty(mock_training_graph, mock_split):
    det = _fast()
    det.fit(mock_training_graph, mock_split)
    assert det.score([]).shape[0] == 0