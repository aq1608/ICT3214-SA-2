"""Four-model comparison and winning-detector selection.

Trains every detector on the IDENTICAL split and runs every model's predictions
through the one shared evaluator, so the numbers are comparable (design
Property 9). Illicit-class AUPRC is the primary metric (Requirement 5.2).

Selection is honest: the winner is the model with the highest **validation**
AUPRC (time steps 30-34). The test split (35-49) is only scored afterwards and
reported, never used to choose. Choosing on test AUPRC would leak the test set
into model selection and overstate the winner's score.

Outputs (when the directories are set):

- ``<results_dir>/<model_id>.json``  - test ``EvaluationResult`` + ``val_auprc``
- ``<results_dir>/comparison.md``    - the comparison table for the report
- ``<checkpoints_dir>/<model_id>.pkl`` - every fitted detector
- ``<checkpoints_dir>/winner.pkl`` + ``winner.json`` - the winning detector,
  loadable with :func:`load_winner` (used by attribution, streaming and the demo)
"""
from __future__ import annotations

import importlib
import json
import os

import numpy as np

from bfp.contracts import DetectorInference, GraphArtifacts, SplitAssignment

from .baseline import IsolationForestDetector, RandomForestDetector
from .graphsage import GraphSageDetector
from .results import PUBLISHED_BENCHMARKS, save_result
from .subgraph_contrastive import SubgraphContrastiveDetector
from .temporal import TemporalGnnDetector

__all__ = [
    "compare_models",
    "load_winner",
    "DEFAULT_DETECTORS",
    "best_f1_over_thresholds",
    "fit_select_refit",
    "per_step_metrics",
    "TEST_PERIODS",
    "train_val_split",
    "training_setup",
]

# Default roster. Caller may pass its own {model_id: detector} mapping.
DEFAULT_DETECTORS = {
    "random_forest": RandomForestDetector,
    "isolation_forest": IsolationForestDetector,
    "graphsage": GraphSageDetector,
    "temporal_gnn": TemporalGnnDetector,
    "subgraph_contrastive": SubgraphContrastiveDetector,
}


def best_f1_over_thresholds(result) -> float:
    """Best illicit F1 across the reported percentile thresholds."""
    return max(result.f1.values()) if result.f1 else 0.0


def _labelled(ids, labels) -> tuple[np.ndarray, np.ndarray]:
    ids = np.asarray(ids, dtype=np.int64)
    y = np.asarray(labels)[ids].astype(np.int64)
    known = y != -1
    return ids[known], y[known]


def _auprc(y_true: np.ndarray, y_score: np.ndarray) -> float | None:
    from sklearn.metrics import average_precision_score

    if y_true.size == 0 or len(np.unique(y_true)) < 2:
        return None
    return float(average_precision_score(y_true, y_score))


#: test-period slices reported next to the per-step rows: before the dark-market
#: shutdown, after it, and step 49 alone (the only test step in Chia et al. 2026)
TEST_PERIODS = {"35-42": (35, 42), "43-49": (43, 49), "49": (49, 49)}


def _counts(y: np.ndarray, s: np.ndarray, threshold: float, lo: int | None = None) -> dict:
    flag = s >= threshold
    tp = int((flag & (y == 1)).sum())
    fp = int((flag & (y == 0)).sum())
    fn = int((~flag & (y == 1)).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {"n": int(y.size), "n_illicit": int((y == 1).sum()), "flagged": int(flag.sum()),
            "tp": tp, "fp": fp, "fn": fn, "precision": p, "recall": r,
            "f1": 2 * p * r / (p + r) if p + r else 0.0, "auprc": _auprc(y, s)}


def per_step_metrics(y_true, scores, time_steps, threshold: float) -> dict:
    """Test metrics per time step and per period, at the model's own threshold.

    Returns ``{"per_step": [{"step", "n", "n_illicit", "flagged", "tp", "fp", "fn",
    "precision", "recall", "f1", "auprc"}, ...], "per_period": {name: {...}}}`` with
    the periods in :data:`TEST_PERIODS`. AUPRC is None where a slice has one class.
    """
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    t = np.asarray(time_steps, dtype=np.int64)
    rows = [{"step": int(k), **_counts(y[t == k], s[t == k], threshold)} for k in np.unique(t)]
    periods = {}
    for name, (lo, hi) in TEST_PERIODS.items():
        m = (t >= lo) & (t <= hi)
        if m.any():
            periods[name] = _counts(y[m], s[m], threshold)
    return {"per_step": rows, "per_period": periods}


def training_setup(config_path: str = "configs/default.yaml",
                   artifacts: str = "artifacts") -> dict:
    """What the headline detectors train on, from the ``detect:`` config section.

    Returns ``{"graph", "split", "refit", "note"}``. Falls back to the real graph
    (``<artifacts>/graph`` + ``splits``) when the config names no training graph or the
    named one has not been built; ``note`` says which data was used.
    """
    import yaml

    det_cfg: dict = {}
    if config_path and os.path.exists(config_path):
        with open(config_path, encoding="utf-8") as fh:
            det_cfg = (yaml.safe_load(fh) or {}).get("detect") or {}
    real_graph, real_split = os.path.join(artifacts, "graph"), os.path.join(artifacts, "splits")
    g, s = det_cfg.get("train_graph"), det_cfg.get("train_split")
    if g and s and artifacts != "artifacts":       # re-root config paths under --artifacts
        g = os.path.join(artifacts, os.path.relpath(g, "artifacts"))
        s = os.path.join(artifacts, os.path.relpath(s, "artifacts"))
    if not (g and s and os.path.isdir(g) and os.path.isdir(s)):
        missing = f" ({g} not built)" if g else ""
        g, s, note = real_graph, real_split, f"real data only{missing}"
    elif os.path.normpath(g) == os.path.normpath(real_graph):
        note = "real data only"
    else:
        note = (f"{os.path.basename(os.path.dirname(os.path.normpath(g)))}-augmented "
                f"(real graph + synthetic illicit rows in train only; val/test 100% real)")
    return {"graph": g, "split": s, "refit": bool(det_cfg.get("refit_train_val", False)),
            "note": note}


def train_val_split(split: SplitAssignment) -> SplitAssignment:
    """The refit split: train = train + validation, no validation, the same test."""
    train = np.union1d(np.asarray(split.train_nodes, dtype=np.int64),
                       np.asarray(split.val_nodes, dtype=np.int64))
    return SplitAssignment(
        train_nodes=train, val_nodes=np.empty((0,), dtype=np.int64),
        test_nodes=np.asarray(split.test_nodes, dtype=np.int64),
        split_rule=f"{split.split_rule} | refit on train+val", seed=split.seed)


def fit_select_refit(
    det,
    graph: GraphArtifacts,
    split: SplitAssignment,
    class_weights: np.ndarray | None = None,
    refit: bool = False,
) -> dict:
    """Fit ``det`` on train, measure it on validation, then optionally refit on train+val.

    The validation AUPRC (used to pick the winner) always comes from the model
    fitted on train only, before any refit. With ``refit`` the detector is then
    retrained on train+val with the settings validation chose: GNNs that early-stop
    rerun for their best epoch count. The test split is never touched here.

    Threshold after the refit:

    * a fixed threshold (Random Forest, GraphSAGE: 0.5 by design) is kept as is;
    * a threshold tuned on validation (``tune_threshold``, the inductive GNNs) is
      carried over as a **flag rate**: the share of validation nodes the train-only
      model flagged. The refit model's threshold is the score that flags that same
      share of the validation nodes. A raw probability does not carry over, because
      retraining on more data shifts the whole score scale (the Temporal GNN's
      tuned 0.57 flagged under 1% of test after the refit). Only validation scores
      are used, never test.

    Returns ``{"val_auprc", "refit", "selection_epoch", "threshold_rule",
    "selection_threshold", "val_flag_rate"}``.
    """
    det.fit(graph, split, class_weights=class_weights)
    val_ids, y_val = _labelled(split.val_nodes, graph.labels)
    val_scores = det.score(val_ids) if val_ids.size else None
    val_auprc = _auprc(y_val, val_scores) if val_ids.size else None
    info = {"val_auprc": val_auprc, "refit": False,
            "selection_epoch": getattr(det, "best_epoch_", None),
            "threshold_rule": "fixed", "selection_threshold": float(det.threshold),
            "val_flag_rate": None}
    if not refit or val_ids.size == 0:
        return info
    threshold = float(det.threshold)
    tuned = bool(getattr(det, "tune_threshold", False))
    rate = float(np.mean(np.asarray(val_scores) >= threshold)) if tuned else 0.0
    if info["selection_epoch"]:            # early-stopped GNN: same number of epochs
        det.epochs = int(info["selection_epoch"])
    det.fit(graph, train_val_split(split), class_weights=class_weights)
    if tuned and 0.0 < rate < 1.0:
        refit_val = np.asarray(det.score(val_ids), dtype=np.float64)
        det._threshold = float(np.clip(np.quantile(refit_val, 1.0 - rate), 0.0, 1.0))
        info.update(threshold_rule="val flag rate", val_flag_rate=rate)
    else:
        det._threshold = threshold         # fixed operating point: unchanged
    info["refit"] = True
    return info


def _comparison_md(table: dict, winner: str | None, published: dict,
                   training_note: str | None = None, refit: bool = False) -> str:
    protocol = ("Winner chosen on **validation** AUPRC (steps 30-34, models fitted on steps "
                "1-29); test (steps 35-49) is reported only.")
    if refit:
        protocol += (" Before the test, every model was **refit on train+val (steps 1-34)** "
                     "with the settings validation chose. Thresholds tuned on validation "
                     "(the inductive GNNs) are carried over as the share of validation "
                     "nodes they flagged, not as a raw score.")
    lines = [
        "# Detector comparison (illicit class)",
        "",
        protocol,
        "",
        *([f"Training data: {training_note}", ""] if training_note else []),
        "| Model | Val AUPRC | Test AUPRC | Test best-F1 | Threshold |",
        "|---|---|---|---|---|",
    ]
    order = sorted(table, key=lambda m: -(table[m]["val_auprc"] or -1.0))
    for m in order:
        r = table[m]
        val = "n/a" if r["val_auprc"] is None else f"{r['val_auprc']:.4f}"
        mark = " **(winner)**" if m == winner else ""
        lines.append(f"| {m}{mark} | {val} | {r['test_auprc']:.4f} | "
                     f"{r['test_best_f1']:.4f} | {r['threshold']:.4f} |")
    if any(table[m].get("per_period") for m in order):
        names = list(TEST_PERIODS)
        lines += ["", "Illicit F1 at each model's own threshold, by test period "
                      "(35-42 before the dark-market shutdown, 43-49 after it; step 49 alone "
                      "is the test set of Chia et al. 2026):", "",
                  "| Model | All test | " + " | ".join(f"Steps {n}" for n in names) + " |",
                  "|---|---|" + "---|" * len(names)]
        for m in order:
            pp = table[m].get("per_period") or {}
            cells = [f"{pp[n]['f1']:.3f} ({pp[n]['tp']}/{pp[n]['n_illicit']})" if n in pp else "-"
                     for n in names]
            lines.append(f"| {m} | {table[m].get('f1_at_threshold', 0.0):.3f} | "
                         + " | ".join(cells) + " |")
        lines += ["", "(caught / illicit in brackets)"]
    if "random_forest_f1" in published:
        lines += ["", f"Published (Weber et al. 2019) illicit F1: RF {published['random_forest_f1']}, "
                      f"GCN {published.get('gcn_f1')}."]
    return "\n".join(lines) + "\n"


def compare_models(
    graph: GraphArtifacts,
    split: SplitAssignment,
    detectors: dict | None = None,
    class_weights: np.ndarray | None = None,
    results_dir: str | None = "artifacts/results",
    evaluator=None,
    verbose: bool = True,
    checkpoints_dir: str | None = "artifacts/checkpoints",
    refit: bool = False,
    training_note: str | None = None,
) -> DetectorInference:
    """Train and compare detectors; return the winner by validation AUPRC.

    Every model is evaluated through the same ``evaluator`` on the test split.
    Results, the comparison table and checkpoints (including the winner) are
    written when ``results_dir`` / ``checkpoints_dir`` are set.

    ``refit``: after its validation AUPRC is measured, each model is refit on
    train+val before the test (see :func:`fit_select_refit`). Selection still
    uses the train-only validation AUPRC. ``training_note`` is written into the
    results and comparison table to say what data the models were trained on.
    """
    from bfp.eval import EvaluatorImpl

    evaluator = evaluator or EvaluatorImpl()
    roster = detectors if detectors is not None else {
        k: v() for k, v in DEFAULT_DETECTORS.items()
    }

    test_ids, y_test = _labelled(split.test_nodes, graph.labels)

    published = PUBLISHED_BENCHMARKS.get("elliptic", {})
    table: dict[str, dict] = {}
    best_id, best_key, best_det = None, None, None

    for model_id, det in roster.items():
        det.model_id = model_id
        info = fit_select_refit(det, graph, split, class_weights=class_weights, refit=refit)
        val_auprc = info["val_auprc"]
        test_scores = det.score(test_ids)
        result = evaluator.evaluate(y_test, test_scores, model_id=model_id)
        if results_dir and test_ids.size:
            # full PR curve + confusion matrix for the dashboard (never fatal)
            try:
                from bfp.eval.curves import pr_curve_summary, save_curve

                save_curve(pr_curve_summary(y_test, test_scores, float(det.threshold),
                                            model_id=model_id), results_dir)
            except Exception as exc:  # noqa: BLE001
                if verbose:
                    print(f"  (no PR curve for {model_id}: {exc})")
        f1 = best_f1_over_thresholds(result)
        ts_test = np.asarray(graph.time_step)[test_ids]
        steps = per_step_metrics(y_test, test_scores, ts_test, float(det.threshold))
        table[model_id] = {
            "val_auprc": val_auprc,
            "test_auprc": result.auprc,
            "test_best_f1": f1,
            "threshold": float(det.threshold),
            "refit_train_val": info["refit"],
            "f1_at_threshold": _counts(y_test, test_scores, float(det.threshold))["f1"],
            "per_period": steps["per_period"],
        }
        if results_dir:
            extra = {"val_auprc": val_auprc, "threshold": float(det.threshold),
                     "refit_train_val": info["refit"]}
            if info["selection_epoch"]:
                extra["selection_epoch"] = int(info["selection_epoch"])
            if info["refit"]:
                extra["threshold_rule"] = info["threshold_rule"]
                extra["selection_threshold"] = info["selection_threshold"]
                if info["val_flag_rate"] is not None:
                    extra["val_flag_rate"] = info["val_flag_rate"]
            if training_note:
                extra["training_data"] = training_note
            extra.update(steps)
            if getattr(det, "best_params_", None):
                extra["best_params"] = det.best_params_
                extra["grid_results"] = getattr(det, "grid_results_", [])
            if getattr(det, "windows_", None):
                extra["windows"] = det.windows_
            save_result(result, results_dir, published=published, extra=extra)
        if checkpoints_dir:
            det.save(os.path.join(checkpoints_dir, f"{model_id}.pkl"))
        if verbose:
            v = "n/a" if val_auprc is None else f"{val_auprc:.4f}"
            print(f"{model_id:22s} val AUPRC={v}  test AUPRC={result.auprc:.4f}  "
                  f"test best-F1={f1:.4f}")
        # Rank on validation; fall back to test only if there is no usable
        # validation set at all (e.g. a toy split), and say so.
        key = val_auprc if val_auprc is not None else -1.0
        if best_key is None or key > best_key:
            best_id, best_key, best_det = model_id, key, det

    if results_dir:
        os.makedirs(results_dir, exist_ok=True)
        with open(os.path.join(results_dir, "comparison.md"), "w", encoding="utf-8") as fh:
            fh.write(_comparison_md(table, best_id, published, training_note=training_note,
                                    refit=refit))

    if checkpoints_dir and best_det is not None:
        best_det.save(os.path.join(checkpoints_dir, "winner.pkl"))
        cls = type(best_det)
        meta = {
            "model_id": best_id,
            "class": f"{cls.__module__}.{cls.__qualname__}",
            "selected_on": "val_auprc",
            **table[best_id],
        }
        with open(os.path.join(checkpoints_dir, "winner.json"), "w", encoding="utf-8") as fh:
            json.dump(meta, fh, indent=2)
            fh.write("\n")

    if verbose and best_id is not None:
        r = table[best_id]
        v = "n/a" if r["val_auprc"] is None else f"{r['val_auprc']:.4f}"
        print(f"winner (by val AUPRC): {best_id}  val={v}  test={r['test_auprc']:.4f}")

    return best_det


def load_winner(checkpoints_dir: str = "artifacts/checkpoints") -> DetectorInference:
    """Load the winning detector written by :func:`compare_models`."""
    with open(os.path.join(checkpoints_dir, "winner.json"), encoding="utf-8") as fh:
        meta = json.load(fh)
    module, _, name = meta["class"].rpartition(".")
    cls = getattr(importlib.import_module(module), name)
    return cls.load(os.path.join(checkpoints_dir, "winner.pkl"))
