"""Evaluation result data model (shared contract).

Import from ``bfp.contracts``.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class EvaluationResult:
    """Result of evaluating a detector, computed by the single shared Evaluator.

    AUPRC on the illicit class is the PRIMARY metric. ``precision``/``recall``/
    ``f1`` are keyed by percentile threshold (e.g. 95..99). All detectors are
    scored through one code path so results are comparable (design Property 9).
    """

    auprc: float
    precision: dict[float, float] = field(default_factory=dict)
    recall: dict[float, float] = field(default_factory=dict)
    f1: dict[float, float] = field(default_factory=dict)
    attribution_accuracy: float | None = None
    attribution_coverage: float | None = None
    processing_time_s: float | None = None
    throughput_rps: float | None = None
    latency_s: float | None = None
    n_illicit: int = 0
    model_id: str = ""
