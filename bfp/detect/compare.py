"""Four-model comparison and winning-detector selection.

Trains all four detectors on the IDENTICAL split, scores the test nodes, and
runs every model's predictions through the one shared `EvaluatorImpl` so the
numbers are comparable (design Property 9). The winner is the model with the
highest illicit-class AUPRC on the test split (the primary metric, Requirement
5.2). Illicit-class F1 is reported alongside AUPRC against the published Weber
et al. figures (Requirement 5.3). See also Requirements 4.6, 5.4.
"""
from __future__ import annotations

import numpy as np

from bfp.contracts import DetectorInference, GraphArtifacts, SplitAssignment

from .baseline import IsolationForestDetector, RandomForestDetector
from .graphsage import GraphSageDetector
from .results import PUBLISHED_BENCHMARKS, save_result
from .subgraph_contrastive import SubgraphContrastiveDetector
from .temporal import TemporalGnnDetector

__all__ = ["compare_models", "DEFAULT_DETECTORS", "best_f1_over_thresholds"]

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


def compare_models(
    graph: GraphArtifacts,
    split: SplitAssignment,
    detectors: dict | None = None,
    class_weights: np.ndarray | None = None,
    results_dir: str | None = "artifacts/results",
    evaluator=None,
    verbose: bool = True,
) -> DetectorInference:
    """Train and compare detectors; return the winning (highest-AUPRC) detector.

    Every model is evaluated through the same `evaluator` on the test split.
    Results are persisted to `results_dir` (one JSON per model) when set.
    """
    from bfp.eval import EvaluatorImpl

    evaluator = evaluator or EvaluatorImpl()
    roster = detectors if detectors is not None else {
        k: v() for k, v in DEFAULT_DETECTORS.items()
    }

    test_ids = np.asarray(split.test_nodes, dtype=np.int64)
    y_true = graph.labels[test_ids].astype(np.int64)
    known = y_true != -1  # test nodes are labelled, but guard anyway
    test_ids, y_true = test_ids[known], y_true[known]

    published = PUBLISHED_BENCHMARKS.get("elliptic", {})
    table = {}
    best_id, best_auprc, best_det = None, -1.0, None

    for model_id, det in roster.items():
        det.model_id = model_id
        det.fit(graph, split, class_weights=class_weights)
        y_score = det.score(test_ids)
        result = evaluator.evaluate(y_true, y_score, model_id=model_id)
        f1 = best_f1_over_thresholds(result)
        table[model_id] = {"auprc": result.auprc, "best_f1": f1}
        if results_dir:
            save_result(result, results_dir, published=published)
        if verbose:
            print(f"{model_id:22s} AUPRC={result.auprc:.4f}  best-F1={f1:.4f}")
        if result.auprc > best_auprc:
            best_id, best_auprc, best_det = model_id, result.auprc, det

    if verbose:
        rf_pub = published.get("random_forest_f1")
        if rf_pub is not None:
            print(f"\npublished Weber RF illicit-F1={rf_pub}  "
                  f"(ours RF best-F1={table.get('random_forest', {}).get('best_f1', float('nan')):.4f})")
        print(f"winner: {best_id} (AUPRC={best_auprc:.4f})")

    return best_det