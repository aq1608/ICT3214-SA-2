"""Provenance labelling for real vs synthetic data.

Shared, frozen contract. Import from ``bfp.contracts``.
"""
from __future__ import annotations

from enum import IntEnum

import numpy as np


class Provenance(IntEnum):
    """Per-row provenance flag.

    REAL marks rows sourced from a real dataset; SYNTHETIC marks rows produced
    by any generator in ``bfp.synth``. Every synthetic row MUST be stamped
    SYNTHETIC (design Property 5).
    """

    REAL = 0
    SYNTHETIC = 1


def all_real(n: int) -> np.ndarray:
    """Return a length-``n`` provenance vector of all REAL."""
    return np.full((n,), int(Provenance.REAL), dtype=np.int8)


def all_synthetic(n: int) -> np.ndarray:
    """Return a length-``n`` provenance vector of all SYNTHETIC."""
    return np.full((n,), int(Provenance.SYNTHETIC), dtype=np.int8)


def is_all_synthetic(provenance: np.ndarray) -> bool:
    """True iff every entry is SYNTHETIC."""
    return bool(np.all(provenance == int(Provenance.SYNTHETIC)))
