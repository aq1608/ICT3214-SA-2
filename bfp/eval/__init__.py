"""Member 6 (shared) - evaluation harness.

One Evaluator used identically by every detector so results are comparable.
"""
from .evaluator import EvaluatorImpl

__all__ = ["EvaluatorImpl"]
