"""Tests for focal loss and honest model selection in ``compare_models`` (Member 4)."""
from __future__ import annotations

import json
import os
import pickle

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("torch_geometric")

import torch
import torch.nn.functional as F

from bfp.detect import (
    SubgraphContrastiveDetector,
    TemporalGnnDetector,
    WalletGraphSageDetector,
    compare_models,
    load_winner,
)
from bfp.detect._inductive import focal_loss


# ----- focal loss -----

def test_focal_gamma0_equals_weighted_ce():
    g = torch.Generator().manual_seed(0)
    logits = torch.randn(50, 2, generator=g)
    y = torch.randint(0, 2, (50,), generator=g)
    w = torch.tensor([1.0, 8.0])
    assert torch.allclose(focal_loss(logits, y, w, gamma=0.0),
                          F.cross_entropy(logits, y, weight=w), atol=1e-6)


def test_focal_downweights_easy_examples():
    y = torch.tensor([0])
    easy = torch.tensor([[5.0, -5.0]])   # confidently right
    hard = torch.tensor([[0.1, 0.0]])    # barely right
    ratio_focal = focal_loss(easy, y, gamma=2.0) / focal_loss(hard, y, gamma=2.0)
    ratio_ce = F.cross_entropy(easy, y) / F.cross_entropy(hard, y)
    assert ratio_focal < ratio_ce


def test_loss_defaults_and_roundtrip(tmp_path, mock_training_graph, mock_split):
    assert TemporalGnnDetector().loss == "focal"
    assert SubgraphContrastiveDetector().loss == "focal"
    assert WalletGraphSageDetector().loss == "ce"   # unchanged: Member 5's scores
    with pytest.raises(ValueError):
        TemporalGnnDetector(loss="mse")
    det = TemporalGnnDetector(hidden_dim=16, heads=2, epochs=3, focal_gamma=1.5)
    det.fit(mock_training_graph, mock_split)
    det.save(str(tmp_path / "t.pkl"))
    back = TemporalGnnDetector.load(str(tmp_path / "t.pkl"))
    assert back.loss == "focal" and back.focal_gamma == 1.5


# ----- compare_models selects on validation, not test -----

class OracleDetector:
    """Scores that are perfect on one split and inverted on the other."""

    def __init__(self, good_on: str) -> None:
        self.good_on = good_on
        self.model_id = f"oracle_{good_on}"
        self.threshold = 0.5
        self._scores = None

    def fit(self, train, split, class_weights=None) -> None:
        y = np.asarray(train.labels).astype(np.float64).clip(0, 1)
        s = np.full(train.num_nodes, 0.5)
        good = np.asarray(split.val_nodes if self.good_on == "val" else split.test_nodes)
        bad = np.asarray(split.test_nodes if self.good_on == "val" else split.val_nodes)
        s[good] = y[good]
        s[bad] = 1.0 - y[bad]
        self._scores = s

    def score(self, node_ids):
        return self._scores[np.asarray(node_ids, dtype=np.int64)]

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "wb") as fh:
            pickle.dump(self, fh)

    @classmethod
    def load(cls, path: str) -> "OracleDetector":
        with open(path, "rb") as fh:
            return pickle.load(fh)


def test_compare_selects_on_validation(tmp_path, mock_training_graph, mock_split):
    res, ck = str(tmp_path / "results"), str(tmp_path / "ck")
    winner = compare_models(
        mock_training_graph, mock_split,
        detectors={"good_on_test": OracleDetector("test"), "good_on_val": OracleDetector("val")},
        results_dir=res, checkpoints_dir=ck, verbose=False,
    )
    # The test-oracle has the higher TEST AUPRC, but selection must ignore test.
    assert winner.good_on == "val"

    meta = json.load(open(os.path.join(ck, "winner.json"), encoding="utf-8"))
    assert meta["model_id"] == "good_on_val" and meta["selected_on"] == "val_auprc"
    assert meta["test_auprc"] < meta["val_auprc"]
    assert load_winner(ck).good_on == "val"

    for mid in ("good_on_test", "good_on_val"):
        assert os.path.exists(os.path.join(ck, f"{mid}.pkl"))
        assert "val_auprc" in json.load(open(os.path.join(res, f"{mid}.json"), encoding="utf-8"))
    table = open(os.path.join(res, "comparison.md"), encoding="utf-8").read()
    assert "good_on_val **(winner)**" in table


def test_compare_with_real_detectors(tmp_path, mock_training_graph, mock_split):
    from bfp.detect import GraphSageDetector, RandomForestDetector

    ck = str(tmp_path / "ck")
    winner = compare_models(
        mock_training_graph, mock_split,
        detectors={
            "random_forest": RandomForestDetector(),
            "graphsage": GraphSageDetector(epochs=3),
            "temporal_gnn": TemporalGnnDetector(hidden_dim=16, heads=2, epochs=3),
        },
        results_dir=str(tmp_path / "results"), checkpoints_dir=ck, verbose=False,
    )
    back = load_winner(ck)
    ids = list(mock_split.test_nodes)
    assert back.model_id == winner.model_id
    assert np.allclose(back.score(ids), winner.score(ids))
