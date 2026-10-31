"""Members 3 & 4 - Detection models.

Four detectors of increasing structural awareness, all behind one interface,
plus the model comparison that selects the winning detector.
  Member 3: RandomForest/IsolationForest baseline, GraphSAGE
  Member 4: Temporal GNN (TGN/TGAT), Subgraph-Contrastive, comparison
"""
from .baseline import IsolationForestDetector, RandomForestDetector
from .compare import compare_models
from .graphsage import GraphSageDetector
from .subgraph_contrastive import SubgraphContrastiveDetector
from .temporal import TemporalGnnDetector

__all__ = [
    "RandomForestDetector",
    "IsolationForestDetector",
    "GraphSageDetector",
    "TemporalGnnDetector",
    "SubgraphContrastiveDetector",
    "compare_models",
]
