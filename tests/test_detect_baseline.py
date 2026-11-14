"""Unit tests for Member 3 baseline detectors (RandomForest / IsolationForest).

These exercise the parts of Member 3 that do not depend on other members: the
scoring contract, class-weighted training, determinism, save/load, and
unknown-id rejection, all against the mock training graph.
"""
from __future__ import annotations

import numpy as np
import pytest

from bfp.detect import IsolationForestDetector, RandomForestDetector

DETECTORS = [RandomForestDetector, IsolationForestDetector]


@pytest.mark.parametrize("Detector", DETECTORS)
def test_score_contract_range_and_length(Detector, mock_training_graph, mock_split):
    det = Detector()
    det.fit(mock_training_graph, mock_split)
    ids = list(mock_split.test_nodes)
    scores = det.score(ids)

    assert scores.shape[0] == len(ids)          # one score per input, in order
    assert np.isfinite(scores).all()            # no NaN/inf
    assert scores.min() >= 0.0 and scores.max() <= 1.0  # in [0, 1]


@pytest.mark.parametrize("Detector", DETECTORS)
def test_score_does_not_mutate_graph(Detector, mock_training_graph, mock_split):
    det = Detector()
    det.fit(mock_training_graph, mock_split)
    before = mock_training_graph.node_features.copy()
    det.score(list(mock_split.test_nodes))
    assert np.array_equal(mock_training_graph.node_features, before)  # purity


@pytest.mark.parametrize("Detector", DETECTORS)
def test_score_graph_covers_all_nodes(Detector, mock_training_graph, mock_split):
    det = Detector()
    det.fit(mock_training_graph, mock_split)
    scores = det.score_graph(mock_training_graph)
    assert scores.shape[0] == mock_training_graph.num_nodes


@pytest.mark.parametrize("Detector", DETECTORS)
def test_unknown_node_id_rejected(Detector, mock_training_graph, mock_split):
    det = Detector()
    det.fit(mock_training_graph, mock_split)
    with pytest.raises(KeyError):
        det.score([mock_training_graph.num_nodes + 5])  # out of range


@pytest.mark.parametrize("Detector", DETECTORS)
def test_score_before_fit_raises(Detector):
    det = Detector()
    with pytest.raises(RuntimeError):
        det.score([0])


@pytest.mark.parametrize("Detector", DETECTORS)
def test_deterministic_under_fixed_seed(Detector, mock_training_graph, mock_split):
    a = Detector()
    a.fit(mock_training_graph, mock_split)
    b = Detector()
    b.fit(mock_training_graph, mock_split)
    ids = list(mock_split.test_nodes)
    assert np.allclose(a.score(ids), b.score(ids), atol=1e-6)


@pytest.mark.parametrize("Detector", DETECTORS)
def test_save_load_round_trip(Detector, mock_training_graph, mock_split, tmp_path):
    det = Detector()
    det.fit(mock_training_graph, mock_split)
    ids = list(mock_split.test_nodes)
    expected = det.score(ids)

    path = str(tmp_path / "model.pkl")
    det.save(path)
    restored = Detector.load(path)
    assert np.allclose(restored.score(ids), expected, atol=1e-6)


def test_random_forest_class_weights_accepted(mock_training_graph, mock_split):
    det = RandomForestDetector()
    # class_weights indexed by label {0, 1}
    det.fit(mock_training_graph, mock_split, class_weights=np.array([1.0, 5.0]))
    scores = det.score(list(mock_split.test_nodes))
    assert np.isfinite(scores).all()


def test_random_forest_learns_separable_signal(mock_training_graph, mock_split):
    """On the separable mock, RF should rank illicit test nodes above licit."""
    det = RandomForestDetector()
    det.fit(mock_training_graph, mock_split)
    test_ids = mock_split.test_nodes
    scores = det.score(list(test_ids))
    labels = mock_training_graph.labels[test_ids]
    if (labels == 1).any() and (labels == 0).any():
        assert scores[labels == 1].mean() > scores[labels == 0].mean()


def test_empty_input_returns_empty(mock_training_graph, mock_split):
    det = RandomForestDetector()
    det.fit(mock_training_graph, mock_split)
    assert det.score([]).shape[0] == 0