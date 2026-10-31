"""Shared pytest fixtures for the bfp test suite.

Group mates: add real fixtures here (sample graph, splits, feeds) as your
packages land. Keep fixture names stable so other members can reuse them.
"""
from __future__ import annotations

import numpy as np
import pytest

from bfp.contracts import GraphArtifacts, Provenance


@pytest.fixture
def tiny_graph() -> GraphArtifacts:
    """A tiny valid graph for smoke tests.

    4 nodes, 3 edges, 2 time steps, labels [licit, illicit, unknown, licit].
    """
    return GraphArtifacts(
        edge_index=np.array([[0, 1, 2], [1, 2, 3]], dtype=np.int64),
        node_features=np.zeros((4, 5), dtype=np.float32),
        time_step=np.array([1, 1, 2, 2], dtype=np.int32),
        labels=np.array([0, 1, -1, 0], dtype=np.int8),
        node_ids=np.arange(4, dtype=np.int64),
        provenance=np.full((4,), int(Provenance.REAL), dtype=np.int8),
    )
