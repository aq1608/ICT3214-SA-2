"""Property-based tests for the shared Evaluator (Member 6).

Property 9 - evaluation determinism & parity: identical (y_true, y_score) -> an
identical EvaluationResult, regardless of which detector produced the scores and
regardless of how many times it is evaluated. Validates Requirements 6.5, 6.6.
"""
from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp

from bfp.eval import EvaluatorImpl, average_precision

_n = st.integers(min_value=2, max_value=300)


@st.composite
def _labels_and_scores(draw):
    n = draw(_n)
    labels = draw(hnp.arrays(np.int64, n, elements=st.integers(0, 1)))
    scores = draw(hnp.arrays(np.float64, n,
                             elements=st.floats(0.0, 1.0, allow_nan=False, allow_infinity=False)))
    return labels, scores


@settings(max_examples=100, deadline=None)
@given(_labels_and_scores())
def test_property_9_deterministic_and_parity(data):
    y, s = data
    ev = EvaluatorImpl()
    a = ev.evaluate(y, s, model_id="model_a")
    b = ev.evaluate(y, s, model_id="model_b")  # "different detector", same scores
    # metric values identical to within 1e-9 regardless of model / repetition
    assert a.auprc == pytest.approx(b.auprc, abs=1e-9)
    for p in a.precision:
        assert a.precision[p] == pytest.approx(b.precision[p], abs=1e-9)
        assert a.recall[p] == pytest.approx(b.recall[p], abs=1e-9)
        assert a.f1[p] == pytest.approx(b.f1[p], abs=1e-9)


@settings(max_examples=100, deadline=None)
@given(_labels_and_scores())
def test_auprc_in_unit_range(data):
    y, s = data
    assert 0.0 <= average_precision(y, s) <= 1.0


def test_auprc_perfect_ranking_is_one():
    y = np.array([0, 0, 1, 1])
    s = np.array([0.1, 0.2, 0.8, 0.9])
    assert average_precision(y, s) == pytest.approx(1.0, abs=1e-9)


def test_auprc_no_positives_is_zero():
    y = np.zeros(5, dtype=np.int64)
    s = np.linspace(0, 1, 5)
    assert average_precision(y, s) == 0.0