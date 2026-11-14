"""Shared evaluation harness.

One Evaluator used identically by every detector so results are comparable.
"""
from .evaluator import (
    EvaluatorImpl,
    average_precision,
    precision_recall_f1_at_threshold,
)

__all__ = ["EvaluatorImpl", "average_precision", "precision_recall_f1_at_threshold"]