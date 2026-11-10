"""Unit tests for the shared Evaluator input validation (Member 6).

Covers Requirements 6.7 (length mismatch) and 6.8 (empty / out-of-range scores),
plus the core metric values on a known example.
"""
from __future__ import annotations

import numpy as np
import pytest

from bfp.eval import EvaluatorImpl


def test_length_mismatch_raises():
    ev = EvaluatorImpl()
    with pytest.raises(ValueError):
        ev.evaluate(np.array([0, 1, 1]), np.array([0.1, 0.2]))


def test_empty_input_raises():
    ev = EvaluatorImpl()
    with pytest.raises(ValueError):
        ev.evaluate(np.array([], dtype=np.int64), np.array([], dtype=np.float64))


def test_score_out_of_range_raises():
    ev = EvaluatorImpl()
    with pytest.raises(ValueError):
        ev.evaluate(np.array([0, 1]), np.array([0.5, 1.5]))
    with pytest.raises(ValueError):
        ev.evaluate(np.array([0, 1]), np.array([-0.1, 0.5]))


def test_unknown_label_rejected():
    ev = EvaluatorImpl()
    with pytest.raises(ValueError):
        ev.evaluate(np.array([0, 1, -1]), np.array([0.1, 0.9, 0.5]))


def test_result_fields_populated():
    ev = EvaluatorImpl()
    y = np.array([0, 0, 1, 1, 0, 1])
    s = np.array([0.1, 0.2, 0.7, 0.9, 0.3, 0.6])
    r = ev.evaluate(y, s, model_id="rf")
    assert r.model_id == "rf"
    assert r.n_illicit == 3
    assert 0.0 <= r.auprc <= 1.0
    assert set(r.precision) == {95.0, 96.0, 97.0, 98.0, 99.0}
    assert r.throughput_rps is not None and r.throughput_rps > 0