"""Statistical validation of synthetic data (Member 2).

MMD + first-Wasserstein distance on node-degree and clustering-coefficient
distributions. See Requirements 3.5, 3.6.
"""
from __future__ import annotations

import numpy as np


class DistributionValidatorImpl:
    """Compute distribution distances between real and synthetic data."""

    def mmd(self, real: np.ndarray, synth: np.ndarray) -> float:
        raise NotImplementedError("bfp.synth.validate.mmd - Member 2")

    def wasserstein1(self, real: np.ndarray, synth: np.ndarray) -> float:
        raise NotImplementedError("bfp.synth.validate.wasserstein1 - Member 2")
