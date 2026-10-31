"""Subgraph-Contrastive detector - SOTA target (Member 4)."""
from __future__ import annotations

from .base import BaseDetector


class SubgraphContrastiveDetector(BaseDetector):
    """Learns illicit subgraph topology; expected best model. Member 4."""

    model_id = "subgraph_contrastive"
