"""Shared evaluation harness (Member 6).

AUPRC (illicit) is the PRIMARY metric; also precision/recall/F1 at the 95th-99th
percentiles, attribution accuracy/coverage, and timing. ONE code path for every
detector (design Property 9). See Requirements 6.1-6.8.
"""
from __future__ import annotations

import numpy as np

from bfp.contracts import EvaluationResult


class EvaluatorImpl:
    """Compute evaluation metrics identically for every detector."""

    def evaluate(self, y_true: np.ndarray, y_score: np.ndarray) -> EvaluationResult:
        """Return an EvaluationResult.

        Raise on length mismatch, empty input, or scores outside [0, 1].
        """
        raise NotImplementedError("bfp.eval.evaluator - Member 6")
