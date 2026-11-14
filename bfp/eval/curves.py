"""Precision-recall curve + confusion-matrix summaries for the dashboard.

`pr_curve_summary` turns test-set labels and scores into a small JSON-safe dict
(a down-sampled PR curve, AUPRC, and the confusion matrix at the operating
threshold). `save_curve` writes it to ``<results_dir>/curves/<model_id>.json``
so the dashboard can draw full PR curves without re-scoring anything.
"""
from __future__ import annotations

import json
import os

import numpy as np

__all__ = ["pr_curve_summary", "save_curve"]


def pr_curve_summary(y_true, y_score, threshold: float = 0.5, model_id: str = "",
                     max_points: int = 200) -> dict:
    """Down-sampled PR curve + confusion matrix at `threshold` (labels 0/1 only)."""
    from sklearn.metrics import average_precision_score, precision_recall_curve

    y = np.asarray(y_true).astype(int)
    s = np.asarray(y_score, dtype=np.float64)
    keep = (y == 0) | (y == 1)
    y, s = y[keep], s[keep]
    if y.size == 0 or y.min() == y.max():
        raise ValueError("need both classes to draw a PR curve")

    precision, recall, thr = precision_recall_curve(y, s)
    # precision/recall have len(thr)+1 points; the last is the (recall 0, precision 1) end
    idx = np.unique(np.linspace(0, len(precision) - 1, num=min(max_points, len(precision)))
                    .round().astype(int))
    pred = s >= float(threshold)
    tp = int(np.sum(pred & (y == 1)))
    fp = int(np.sum(pred & (y == 0)))
    fn = int(np.sum(~pred & (y == 1)))
    tn = int(np.sum(~pred & (y == 0)))
    return {
        "model_id": model_id,
        "n": int(y.size), "positives": int(y.sum()),
        "auprc": float(average_precision_score(y, s)),
        "threshold": float(threshold),
        "precision": [float(precision[i]) for i in idx],
        "recall": [float(recall[i]) for i in idx],
        "thresholds": [float(thr[min(i, len(thr) - 1)]) for i in idx],
        "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
    }


def save_curve(summary: dict, results_dir: str = "artifacts/results") -> str:
    """Write a `pr_curve_summary` to ``<results_dir>/curves/<model_id>.json``."""
    out_dir = os.path.join(results_dir, "curves")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{summary.get('model_id') or 'model'}.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
        fh.write("\n")
    return path
