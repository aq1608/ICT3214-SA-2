"""Four-model comparison and winning-detector selection (Member 4).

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
  loadable with :func:`load_winner` (handed to Members 5 & 6)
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


def _comparison_md(table: dict, winner: str | None, published: dict) -> str:
    lines = [
        "# Detector comparison (illicit class)",
        "",
        "Winner chosen on **validation** AUPRC (steps 30-34); test (steps 35-49) "
        "is reported only.",
        "",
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
) -> DetectorInference:
    """Train and compare detectors; return the winner by validation AUPRC.

    Every model is evaluated through the same ``evaluator`` on the test split.
    Results, the comparison table and checkpoints (including the winner) are
    written when ``results_dir`` / ``checkpoints_dir`` are set.
    """
    from bfp.eval import EvaluatorImpl

    evaluator = evaluator or EvaluatorImpl()
    roster = detectors if detectors is not None else {
        k: v() for k, v in DEFAULT_DETECTORS.items()
    }

    val_ids, y_val = _labelled(split.val_nodes, graph.labels)
    test_ids, y_test = _labelled(split.test_nodes, graph.labels)

    published = PUBLISHED_BENCHMARKS.get("elliptic", {})
    table: dict[str, dict] = {}
    best_id, best_key, best_det = None, None, None

    for model_id, det in roster.items():
        det.model_id = model_id
        det.fit(graph, split, class_weights=class_weights)
        val_auprc = _auprc(y_val, det.score(val_ids)) if val_ids.size else None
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
        table[model_id] = {
            "val_auprc": val_auprc,
            "test_auprc": result.auprc,
            "test_best_f1": f1,
            "threshold": float(det.threshold),
        }
        if results_dir:
            save_result(result, results_dir, published=published,
                        extra={"val_auprc": val_auprc, "threshold": float(det.threshold)})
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
            fh.write(_comparison_md(table, best_id, published))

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
