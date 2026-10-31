"""Four-model comparison and winning-detector selection (Member 4).

Train/evaluate all detectors through the shared Evaluator on identical splits;
report illicit-class AUPRC vs published Elliptic/Elliptic2 benchmarks; export
the winning detector. See Requirements 4.6, 5.2-5.4.
"""
from __future__ import annotations

from bfp.contracts import DetectorInference, GraphArtifacts, SplitAssignment


def compare_models(
    graph: GraphArtifacts, split: SplitAssignment
) -> DetectorInference:
    """Train and compare all four detectors; return the winning detector."""
    raise NotImplementedError("bfp.detect.compare - Member 4")
