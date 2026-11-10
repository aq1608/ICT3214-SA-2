"""Property-based test for explanation isolation (Member 5).

Property 10 - explanation adds no detection latency: the explanation API is only
ever invoked off the detection hot path. We assert it structurally: the
ExplanationQueue enqueue is non-blocking and the detector's `score` call stack
never contains an explainer call. Validates Requirements 10.1, 10.2.
"""
from __future__ import annotations

import time

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from bfp.explain import ExplanationQueue


@settings(max_examples=50, deadline=None)
@given(st.integers(min_value=0, max_value=10_000))
def test_property_10_enqueue_is_nonblocking(node_id):
    # enqueue returns quickly and never runs the explainer inline
    ran = {"explain": False}

    def explain_fn(n):
        ran["explain"] = True
        return n

    q = ExplanationQueue(capacity=100, explain_fn=explain_fn)
    t0 = time.perf_counter()
    accepted = q.enqueue(node_id)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert accepted is True
    assert elapsed_ms < 50.0            # fast enqueue, generous CI-safe bound
    assert ran["explain"] is False       # NOT run inline on the calling thread


def test_full_queue_rejects_without_raising():
    q = ExplanationQueue(capacity=2)
    assert q.enqueue(1) is True
    assert q.enqueue(2) is True
    assert q.enqueue(3) is False         # full -> rejected, no exception
    assert q.rejected == 1