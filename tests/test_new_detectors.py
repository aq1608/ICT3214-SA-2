"""Tests for the models and training techniques taken from Chia et al. (2026).

GATv2 / GCN detectors, sliding-window warm-start training, gradient clipping and
the plateau learning-rate schedule (with its replay in the train+val refit), the
recency-weighted and validation-tuned Random Forest, and per-step test metrics.
"""
from __future__ import annotations

import json

import numpy as np
import pytest

from bfp.detect import RandomForestDetector, TunedRandomForestDetector, compare_models
from bfp.detect.compare import fit_select_refit, per_step_metrics, train_val_split


# --------------------------------------------------------------------------- #
# per-step metrics
# --------------------------------------------------------------------------- #
def test_per_step_metrics_counts():
    y = np.array([1, 0, 1, 0, 1, 0])
    s = np.array([0.9, 0.2, 0.1, 0.8, 0.7, 0.1])
    t = np.array([35, 35, 43, 43, 49, 49])
    out = per_step_metrics(y, s, t, 0.5)
    by = {r["step"]: r for r in out["per_step"]}
    assert by[35]["tp"] == 1 and by[35]["fp"] == 0 and by[35]["f1"] == pytest.approx(1.0)
    assert by[43]["tp"] == 0 and by[43]["fp"] == 1 and by[43]["fn"] == 1
    assert by[49]["recall"] == pytest.approx(1.0)
    pp = out["per_period"]
    assert pp["35-42"]["n"] == 2 and pp["43-49"]["n"] == 4 and pp["49"]["n"] == 2
    assert pp["43-49"]["tp"] == 1 and pp["43-49"]["n_illicit"] == 2


def test_per_step_auprc_none_for_one_class():
    out = per_step_metrics([0, 0], [0.1, 0.2], [40, 40], 0.5)
    assert out["per_step"][0]["auprc"] is None


def test_compare_models_writes_per_step(tmp_path, mock_training_graph, mock_split):
    compare_models(mock_training_graph, mock_split,
                   detectors={"random_forest": RandomForestDetector()},
                   results_dir=str(tmp_path / "res"), checkpoints_dir=None, verbose=False)
    res = json.loads((tmp_path / "res" / "random_forest.json").read_text())
    assert res["per_step"] and {"step", "f1", "tp"} <= set(res["per_step"][0])
    # the mock test steps (4-5) fall in no reported period; check the table directly
    from bfp.detect.compare import _comparison_md

    pp = per_step_metrics([1, 0, 1], [0.9, 0.1, 0.2], [35, 35, 49], 0.5)["per_period"]
    md = _comparison_md({"m": {"val_auprc": 0.5, "test_auprc": 0.5, "test_best_f1": 0.5,
                               "threshold": 0.5, "f1_at_threshold": 0.67, "per_period": pp}},
                        "m", {})
    assert "by test period" in md and "(1/1)" in md and "(0/1)" in md


# --------------------------------------------------------------------------- #
# Random Forest: recency weighting + validation tuning
# --------------------------------------------------------------------------- #
def test_recency_weights_halve_per_half_life(mock_training_graph):
    det = RandomForestDetector(recency_half_life=1.0)
    rows = np.arange(mock_training_graph.num_nodes)
    w = det._row_weights(mock_training_graph, rows)
    ts = mock_training_graph.time_step[rows]
    newest, older = w[ts == ts.max()], w[ts == ts.max() - 1]
    assert np.allclose(newest, 1.0) and np.allclose(older, 0.5)
    assert RandomForestDetector()._row_weights(mock_training_graph, rows) is None


def test_tuned_rf_selects_on_val_and_reuses_on_refit(tmp_path, mock_training_graph, mock_split):
    grid = {"trees": [(10, None), (20, 5)], "recency_half_life": [None, 1.0]}
    det = TunedRandomForestDetector(grid=grid)
    info = fit_select_refit(det, mock_training_graph, mock_split, refit=True)
    assert len(det.grid_results_) == 4
    best = max(det.grid_results_, key=lambda r: r["val_auprc"])
    assert info["val_auprc"] == pytest.approx(best["val_auprc"])
    assert det.n_estimators == det.best_params_["n_estimators"]
    assert det.recency_half_life == det.best_params_["recency_half_life"]
    det.save(str(tmp_path / "rf.pkl"))
    again = TunedRandomForestDetector.load(str(tmp_path / "rf.pkl"))
    assert again.best_params_ == det.best_params_
    ids = mock_split.test_nodes
    assert np.allclose(again.score(ids), det.score(ids))


# --------------------------------------------------------------------------- #
# GNNs
# --------------------------------------------------------------------------- #
torch = pytest.importorskip("torch")
pytest.importorskip("torch_geometric")

from bfp.detect import GatV2Detector, GcnDetector  # noqa: E402


@pytest.mark.parametrize("cls,kw", [(GcnDetector, {}), (GatV2Detector, {"heads": 2})])
def test_gnn_fit_score_save_load(tmp_path, mock_training_graph, mock_split, cls, kw):
    det = cls(hidden_dim=16, epochs=8, patience=4, **kw)
    det.fit(mock_training_graph, mock_split)
    s = det.score_graph(mock_training_graph)
    assert s.shape == (mock_training_graph.num_nodes,) and ((s >= 0) & (s <= 1)).all()
    det.save(str(tmp_path / "m.pkl"))
    again = cls.load(str(tmp_path / "m.pkl"))
    assert np.allclose(again.score_graph(mock_training_graph), s, atol=1e-6)


def test_gat_batchnorm_keeps_components_independent(mock_training_graph, mock_split):
    """Eval-mode BatchNorm is per-node, so a node's score ignores other components."""
    from dataclasses import replace

    det = GatV2Detector(hidden_dim=16, heads=2, epochs=4)
    det.fit(mock_training_graph, mock_split)
    g = mock_training_graph
    one = replace(g, node_features=g.node_features[:1], time_step=g.time_step[:1],
                  labels=g.labels[:1], node_ids=g.node_ids[:1], provenance=g.provenance[:1],
                  edge_index=np.zeros((2, 0), dtype=np.int64))
    alone = det.score_graph(one)[0]
    two = replace(one, node_features=np.vstack([g.node_features[:1], g.node_features[5:6]]),
                  time_step=g.time_step[[0, 5]], labels=g.labels[[0, 5]],
                  node_ids=np.arange(2), provenance=g.provenance[[0, 5]])
    assert det.score_graph(two)[0] == pytest.approx(alone, abs=1e-6)


def test_lr_schedule_records_and_replays_cuts(mock_training_graph, mock_split):
    det = GcnDetector(hidden_dim=16, epochs=40, patience=40, lr_schedule=True,
                      lr_patience=2, grad_clip=1.0)
    det.fit(mock_training_graph, mock_split)
    assert all(e <= det.best_epoch_ for e in det.lr_drops_)
    drops = list(det.lr_drops_)
    det.epochs = det.best_epoch_
    det.fit(mock_training_graph, train_val_split(mock_split))      # refit: no validation
    assert det.lr_drops_ == drops                                  # replayed, not re-learned


def test_rolling_window_trains_per_window(tmp_path, mock_training_graph, mock_split):
    det = GatV2Detector(hidden_dim=16, heads=2, window=1, window_epochs=5, window_patience=2)
    det.fit(mock_training_graph, mock_split)
    # mock train steps are 1..2 -> one window (train 1, val 2) + the final window (train 2)
    assert [w["val_step"] for w in det.windows_] == [2, None]
    assert det.best_epoch_ is None and det._in_mean is not None
    assert det.val_auprc_ is None or 0.0 <= det.val_auprc_ <= 1.0
    s = det.score(mock_split.test_nodes)
    assert np.isfinite(s).all() and ((s >= 0) & (s <= 1)).all()
    det.save(str(tmp_path / "r.pkl"))
    again = GatV2Detector.load(str(tmp_path / "r.pkl"))
    assert again.window == 1 and np.allclose(again._in_mean, det._in_mean)
    assert np.allclose(again.score_graph(mock_training_graph),
                       det.score_graph(mock_training_graph), atol=1e-6)


def test_rolling_refit_extends_windows_and_never_sees_test(mock_training_graph, mock_split):
    det = GcnDetector(hidden_dim=16, window=1, window_epochs=3)
    fit_select_refit(det, mock_training_graph, mock_split, refit=True)
    last = det.windows_[-1]["train_steps"][1]
    test_steps = set(np.asarray(mock_training_graph.time_step)[mock_split.test_nodes].tolist())
    assert last == 3 and last < min(test_steps)          # refit reaches the val step only


def test_dashboard_per_step_rows():
    from bfp.dashboard.pages import per_period_rows, per_step_rows

    res = {"m": {"per_step": [{"step": 35, "f1": 0.5, "recall": 0.4, "precision": 0.6,
                               "n_illicit": 10, "tp": 4, "fp": 2}],
                 "per_period": {"35-42": {"f1": 0.5, "tp": 4, "n_illicit": 10}}},
           "old": {}}
    rows = per_step_rows(res)
    assert rows == [{"model": "m", "step": 35, "F1": 0.5, "Recall": 0.4, "Precision": 0.6,
                     "illicit": 10, "caught": 4, "false alarms": 2}]
    pr = per_period_rows(res)
    assert len(pr) == 1 and pr[0]["Steps 35-42 caught"] == "4/10"
    assert pr[0]["Step 49 only F1"] is None
