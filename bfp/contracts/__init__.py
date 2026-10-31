"""Shared, frozen contracts for the bfp pipeline.

Every other bfp subpackage imports ONLY from here. This package contains data
models, enums, Protocol interfaces, and validation helpers - no business logic.
"""
from __future__ import annotations

from .inference import (
    ActorClusterer,
    AddressCanonicalizer,
    AttackMapper,
    Detector,
    DetectorInference,
    DistributionValidator,
    Evaluator,
    Explainer,
    FeedMatcher,
    ForensicReporter,
    FundFlowTracer,
    Generator,
    GraphBuilder,
    StixExporter,
    StreamingScorer,
    TemporalSplitter,
)
from .metrics import EvaluationResult
from .provenance import Provenance, all_real, all_synthetic, is_all_synthetic
from .schema import (
    ActorCluster,
    AddressIndex,
    Attribution,
    Explanation,
    FeedHit,
    ForensicReport,
    GraphArtifacts,
    NodeFeatures,
    Path,
    SplitAssignment,
)
from .validation import LeakageError, SchemaError, StixValidationError, validate_graph

__all__ = [
    # enums + helpers
    "Provenance",
    "all_real",
    "all_synthetic",
    "is_all_synthetic",
    # data models
    "GraphArtifacts",
    "AddressIndex",
    "SplitAssignment",
    "NodeFeatures",
    "FeedHit",
    "ActorCluster",
    "Attribution",
    "Explanation",
    "Path",
    "ForensicReport",
    "EvaluationResult",
    # protocols
    "DetectorInference",
    "GraphBuilder",
    "TemporalSplitter",
    "AddressCanonicalizer",
    "Generator",
    "DistributionValidator",
    "Detector",
    "Evaluator",
    "FeedMatcher",
    "ActorClusterer",
    "AttackMapper",
    "StixExporter",
    "Explainer",
    "FundFlowTracer",
    "ForensicReporter",
    "StreamingScorer",
    # validation
    "validate_graph",
    "SchemaError",
    "LeakageError",
    "StixValidationError",
]
