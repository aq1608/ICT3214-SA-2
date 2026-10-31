"""Classical feature-based baselines (Member 3)."""
from __future__ import annotations

from .base import BaseDetector


class RandomForestDetector(BaseDetector):
    """Random Forest baseline (class-weighted). Member 3."""

    model_id = "random_forest"


class IsolationForestDetector(BaseDetector):
    """Isolation Forest anomaly baseline / control. Member 3."""

    model_id = "isolation_forest"
