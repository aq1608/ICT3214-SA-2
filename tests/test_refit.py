"""Tests for the train+val refit protocol and the configured training data.

``fit_select_refit``: validation AUPRC comes from the train-only fit (that is what
picks the winner), then the model is refit on train+val, keeping the threshold and
(for early-stopped GNNs) the epoch count that validation chose. The test split is
never part of any fit.
"""
from __future__ import annotations

import json

import numpy as np
import pytest

from bfp.detect import RandomForestDetector, compare_models
from bfp.detect.compare import fit_select_refit, train_val_split, training_setup


def test_train_val_split_merges_train_and_val_only(mock_split):
    r = train_val_split(mock_split)
    assert np.array_equal(r.train_nodes, np.union1d(mock_split.train_nodes, mock_split.val_nodes))
    assert r.val_nodes.size == 0
    assert np.array_equal(r.test_nodes, mock_split.test_nodes)
    assert not set(r.train_nodes.tolist()) & set(r.test_nodes.tolist())
    assert "refit" in r.split_rule


class _Recorder(RandomForestDetector):
    """Random Forest that remembers which rows each fit saw."""

    def __init__(self):
        super().__init__(threshold=0.37)
        self.fits: list[np.ndarray] = []

    def fit(self, train, split, class_weights=None):
        self.fits.append(np.asarray(split.train_nodes, dtype=np.int64).copy())
        super().fit(train, split, class_weights=class_weights)


def test_refit_fits_twice_and_never_on_test(mock_training_graph, mock_split):
    det = _Recorder()
    info = fit_select_refit(det, mock_training_graph, mock_split, refit=True)
    assert info["refit"] is True and info["val_auprc"] is not None
    assert len(det.fits) == 2
    first, second = det.fits
    assert np.array_equal(first, mock_split.train_nodes)
    assert set(second.tolist()) == set(mock_split.train_nodes.tolist()) | set(
        mock_split.val_nodes.tolist())
    test = set(np.asarray(mock_split.test_nodes).tolist())
    assert not (set(first.tolist()) | set(second.tolist())) & test
    assert det.threshold == pytest.approx(0.37)


def test_no_refit_fits_once(mock_training_graph, mock_split):
    det = _Recorder()
    info = fit_select_refit(det, mock_training_graph, mock_split, refit=False)
    assert info["refit"] is False and len(det.fits) == 1


def test_val_auprc_is_from_the_train_only_fit(mock_training_graph, mock_split):
    from bfp.detect.compare import _auprc, _labelled

    plain = RandomForestDetector()
    plain.fit(mock_training_graph, mock_split)
    ids, y = _labelled(mock_split.val_nodes, mock_training_graph.labels)
    expected = _auprc(y, plain.score(ids))
    info = fit_select_refit(RandomForestDetector(), mock_training_graph, mock_split, refit=True)
    assert info["val_auprc"] == pytest.approx(expected)


def test_compare_models_records_the_protocol(tmp_path, mock_training_graph, mock_split):
    compare_models(mock_training_graph, mock_split,
                   detectors={"random_forest": RandomForestDetector()},
                   results_dir=str(tmp_path / "res"), checkpoints_dir=str(tmp_path / "ck"),
                   verbose=False, refit=True, training_note="unit-test data")
    res = json.loads((tmp_path / "res" / "random_forest.json").read_text())
    assert res["refit_train_val"] is True and res["training_data"] == "unit-test data"
    assert res["val_auprc"] is not None
    md = (tmp_path / "res" / "comparison.md").read_text()
    assert "refit on train+val" in md and "unit-test data" in md
    winner = json.loads((tmp_path / "ck" / "winner.json").read_text())
    assert winner["refit_train_val"] is True and winner["selected_on"] == "val_auprc"


def test_refit_gnn_reuses_best_epoch_and_carries_flag_rate(mock_training_graph, mock_split):
    pytest.importorskip("torch")
    pytest.importorskip("torch_geometric")
    from bfp.detect import TemporalGnnDetector
    from bfp.detect.compare import _labelled

    det = TemporalGnnDetector(hidden_dim=16, heads=2, epochs=20, patience=4, eval_every=1)
    det.fit(mock_training_graph, mock_split)
    best, thr = det.best_epoch_, det.threshold
    val_ids, _ = _labelled(mock_split.val_nodes, mock_training_graph.labels)
    rate = float(np.mean(det.score(val_ids) >= thr))
    det2 = TemporalGnnDetector(hidden_dim=16, heads=2, epochs=20, patience=4, eval_every=1)
    info = fit_select_refit(det2, mock_training_graph, mock_split, refit=True)
    assert info["selection_epoch"] == best
    assert det2.epochs == best
    assert info["selection_threshold"] == pytest.approx(thr)
    if 0.0 < rate < 1.0:
        assert info["threshold_rule"] == "val flag rate"
        assert info["val_flag_rate"] == pytest.approx(rate)
        expected = np.quantile(det2.score(val_ids), 1.0 - rate)
        assert det2.threshold == pytest.approx(float(np.clip(expected, 0, 1)))
    else:
        assert det2.threshold == pytest.approx(thr)
    scores = det2.score(mock_split.test_nodes)
    assert np.isfinite(scores).all() and ((scores >= 0) & (scores <= 1)).all()


class _ShiftedTuned(RandomForestDetector):
    """A 'tuned-threshold' detector whose refit scores come out on a lower scale."""

    tune_threshold = True

    def __init__(self):
        super().__init__(threshold=0.5)
        self.n_fits = 0

    def fit(self, train, split, class_weights=None):
        self.n_fits += 1
        super().fit(train, split, class_weights=class_weights)

    def score(self, node_ids):
        s = super().score(node_ids)
        return s * 0.5 if self.n_fits > 1 else s


def test_flag_rate_survives_a_score_shift(mock_training_graph, mock_split):
    from bfp.detect.compare import _labelled

    det = _ShiftedTuned()
    info = fit_select_refit(det, mock_training_graph, mock_split, refit=True)
    val_ids, _ = _labelled(mock_split.val_nodes, mock_training_graph.labels)
    rate = info["val_flag_rate"]
    if rate is None:
        pytest.skip("mock validation scores give no usable flag rate")
    assert info["threshold_rule"] == "val flag rate"
    assert det.threshold < 0.5                  # moved down with the scores
    flagged = float(np.mean(det.score(val_ids) >= det.threshold))
    assert flagged == pytest.approx(rate, abs=1.0 / max(val_ids.size, 1) + 1e-9)


def test_fixed_threshold_is_kept_after_refit(mock_training_graph, mock_split):
    info = fit_select_refit(RandomForestDetector(), mock_training_graph, mock_split, refit=True)
    assert info["threshold_rule"] == "fixed" and info["val_flag_rate"] is None


def _write_cfg(path, **detect):
    import yaml

    path.write_text(yaml.safe_dump({"detect": detect}), encoding="utf-8")
    return str(path)


def test_training_setup_reads_config(tmp_path):
    root = tmp_path / "artifacts"
    for d in ("graph", "splits", "synth/smote/graph", "synth/smote/splits"):
        (root / d).mkdir(parents=True)
    cfg = _write_cfg(tmp_path / "c.yaml", train_graph="artifacts/synth/smote/graph",
                     train_split="artifacts/synth/smote/splits", refit_train_val=True)
    s = training_setup(cfg, str(root))
    assert s["refit"] is True
    assert s["graph"].replace("\\", "/").endswith("synth/smote/graph")
    assert s["note"].startswith("smote-augmented")


def test_training_setup_falls_back_to_real_data(tmp_path):
    root = tmp_path / "artifacts"
    cfg = _write_cfg(tmp_path / "c.yaml", train_graph="artifacts/synth/smote/graph",
                     train_split="artifacts/synth/smote/splits")
    s = training_setup(cfg, str(root))          # augmented graph never built
    assert s["graph"] == str(root / "graph") and s["refit"] is False
    assert s["note"].startswith("real data only")
    assert training_setup(str(tmp_path / "missing.yaml"), str(root))["note"] == "real data only"
