"""GraphSAGE static GNN (Member 3)."""
from __future__ import annotations

from .base import BaseDetector


class GraphSageDetector(BaseDetector):
    """Static GNN learning the wallet-transaction network structure. Member 3."""

    model_id = "graphsage"
