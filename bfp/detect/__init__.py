"""Detection models.

Four detectors of increasing structural awareness, all behind one interface,
plus the model comparison that selects the winning detector.
"""
from .baseline import IsolationForestDetector, RandomForestDetector
from .compare import compare_models, load_winner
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
    "IsolationForestDetector",
    "GraphSageDetector",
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