"""Detection models.

Four detectors of increasing structural awareness, all behind one interface,
plus the model comparison that selects the winning detector.
"""
from .baseline import IsolationForestDetector, RandomForestDetector, TunedRandomForestDetector
from .compare import compare_models, load_winner
from .gat import GatV2Detector, GcnDetector
from .graphsage import GraphSageDetector
from .results import (
    PUBLISHED_BENCHMARKS,
    load_all_results,
    load_result,
    save_result,
)
from .subgraph_contrastive import SubgraphContrastiveDetector
from .temporal import TemporalGnnDetector
from .wallet import WalletGraphSageDetector

__all__ = [
    "RandomForestDetector",
    "TunedRandomForestDetector",
    "IsolationForestDetector",
    "GraphSageDetector",
    "GatV2Detector",
    "GcnDetector",
    "TemporalGnnDetector",
    "SubgraphContrastiveDetector",
    "WalletGraphSageDetector",
    "compare_models",
    "load_winner",
    "save_result",
    "load_result",
    "load_all_results",
    "PUBLISHED_BENCHMARKS",
]