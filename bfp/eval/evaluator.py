"""Shared evaluation harness.

One `EvaluatorImpl.evaluate` is used by EVERY detector so results are directly
comparable (design Property 9 - evaluation determinism & parity). AUPRC on the
illicit class is the PRIMARY metric (Requirement 6.1); precision/recall/F1 are
reported at the 95th-99th percentile operating thresholds (6.2); attribution
accuracy/coverage and timing are optional add-ons (6.3, 6.4). Input is validated
up front (6.7, 6.8).

Pure numpy: the metric path has no sklearn/torch dependency, so it is
deterministic and installs with the base package. Scores are P(illicit) in
[0, 1]; labels are 1 illicit, 0 licit (unknown -1 must be filtered out by the
caller before evaluation).
"""
from __future__ import annotations

import time

import numpy as np

from bfp.contracts import EvaluationResult

__all__ = ["EvaluatorImpl", "average_precision", "precision_recall_f1_at_threshold"]

_PERCENTILES = (95, 96, 97, 98, 99)


def average_precision(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Area under the precision-recall curve for the positive (illicit) class.

    Uses the step-wise AP estimator sum_k (R_k - R_{k-1}) * P_k over the score
    ranking (the same definition as sklearn.average_precision_score), evaluated
    in one deterministic pass. Returns 0.0 when there are no positives.
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    y_score = np.asarray(y_score, dtype=np.float64)
    n_pos = int((y_true == 1).sum())
    if n_pos == 0:
        return 0.0

    # Sort by score descending; break ties deterministically by original index.
    order = np.lexsort((np.arange(y_score.size), -y_score))
    y_sorted = y_true[order]

    tp = np.cumsum(y_sorted == 1)
    fp = np.cumsum(y_sorted == 0)
    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / n_pos

    # AP = sum of precision at each threshold weighted by the recall increment.
    recall_prev = np.concatenate([[0.0], recall[:-1]])
    ap = float(np.sum((recall - recall_prev) * precision))
    return max(0.0, min(1.0, ap))


def precision_recall_f1_at_threshold(
    y_true: np.ndarray, y_score: np.ndarray, threshold: float
) -> tuple[float, float, float]:
    """Precision, recall, F1 for the illicit class at a score cut-off."""
    y_true = np.asarray(y_true, dtype=np.int64)
    pred = np.asarray(y_score, dtype=np.float64) >= threshold
    tp = int((pred & (y_true == 1)).sum())
    fp = int((pred & (y_true == 0)).sum())
    fn = int((~pred & (y_true == 1)).sum())
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return precision, recall, f1


class EvaluatorImpl:
    """Compute evaluation metrics identically for every detector."""

    def evaluate(
        self,
        y_true: np.ndarray,
        y_score: np.ndarray,
        *,
        model_id: str = "",
        attribution_accuracy: float | None = None,
        attribution_coverage: float | None = None,
        processing_time_s: float | None = None,
    ) -> EvaluationResult:
        """Return an :class:`EvaluationResult`.

        Raises:
            ValueError: on length mismatch, empty input, or any score outside
                [0, 1] (Requirements 6.7, 6.8).
        """
        t0 = time.perf_counter()
        y_true = np.asarray(y_true)
        y_score = np.asarray(y_score, dtype=np.float64)

        if y_true.shape[0] != y_score.shape[0]:
            raise ValueError(
                f"length mismatch: y_true has {y_true.shape[0]}, "
                f"y_score has {y_score.shape[0]}")
        if y_true.size == 0:
            raise ValueError("empty input: nothing to evaluate")
        if not np.isfinite(y_score).all():
            raise ValueError("y_score contains NaN/inf")
        if y_score.min() < 0.0 or y_score.max() > 1.0:
            raise ValueError("y_score has values outside [0, 1]")

        y_true = y_true.astype(np.int64)
        if not np.isin(y_true, (0, 1)).all():
            raise ValueError("y_true must contain only 0/1 (filter unknown -1 first)")

        auprc = average_precision(y_true, y_score)

        precision: dict[float, float] = {}
        recall: dict[float, float] = {}
        f1: dict[float, float] = {}
        for p in _PERCENTILES:
            thr = float(np.percentile(y_score, p))
            pr, rc, fs = precision_recall_f1_at_threshold(y_true, y_score, thr)
            precision[float(p)] = pr
            recall[float(p)] = rc
            f1[float(p)] = fs

        n = int(y_true.size)
        elapsed = float(processing_time_s if processing_time_s is not None
                        else time.perf_counter() - t0)
        throughput = (n / elapsed) if elapsed > 0 else None
        latency = (elapsed / n) if n else None

        return EvaluationResult(
            auprc=auprc,
            precision=precision,
            recall=recall,
            f1=f1,
            attribution_accuracy=attribution_accuracy,
            attribution_coverage=attribution_coverage,
            processing_time_s=elapsed,
            throughput_rps=throughput,
            latency_s=latency,
            n_illicit=int((y_true == 1).sum()),
            model_id=model_id,
        )