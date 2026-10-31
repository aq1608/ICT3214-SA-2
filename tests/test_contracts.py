"""Tests for the shared bfp.contracts package (implemented, not skipped)."""
from __future__ import annotations

import numpy as np
import pytest

from bfp.contracts import (
    Provenance,
    SchemaError,
    all_synthetic,
    is_all_synthetic,
    validate_graph,
)


def test_provenance_values():
    assert int(Provenance.REAL) == 0
    assert int(Provenance.SYNTHETIC) == 1


def test_all_synthetic_helper():
    assert is_all_synthetic(all_synthetic(5))


def test_validate_graph_accepts_valid(tiny_graph):
    assert validate_graph(tiny_graph) is True


def test_validate_graph_rejects_bad_label(tiny_graph):
    from dataclasses import replace

    bad = replace(tiny_graph, labels=np.array([0, 1, 5, 0], dtype=np.int8))
    with pytest.raises(SchemaError):
        validate_graph(bad)


def test_validate_graph_rejects_edge_out_of_range(tiny_graph):
    from dataclasses import replace

    bad = replace(
        tiny_graph, edge_index=np.array([[0, 1], [1, 99]], dtype=np.int64)
    )
    with pytest.raises(SchemaError):
        validate_graph(bad)
