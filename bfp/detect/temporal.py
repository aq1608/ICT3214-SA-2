"""Temporal GNN - TGN / TGAT (Member 4)."""
from __future__ import annotations

from .base import BaseDetector


class TemporalGnnDetector(BaseDetector):
    """Dynamic GNN adding transaction timing. Member 4."""

    model_id = "temporal_gnn"
