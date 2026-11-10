"""Property-based tests for the streaming scorer (Member 6).

Property 11 - streaming window soundness: score_window(t) only scores nodes with
time in [t - window_size, t]. Validates Requirement 11.1.
"""
from __future__ import annotations

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from bfp.stream import StreamingScorerImpl, TxEvent


class _AllActiveDetector:
    """Records which node ids it is asked to score; returns constant 0.5."""

    model_id = "mock"
    threshold = 0.5

    def __init__(self):
        self.scored: list[int] = []

    def score(self, node_ids):
        ids = list(node_ids)
        self.scored.extend(int(i) for i in ids)
        return np.full(len(ids), 0.5, dtype=np.float64)


# events as (node_id, time) with non-decreasing time
@st.composite
def _event_stream(draw):
    n = draw(st.integers(min_value=1, max_value=40))
    times = sorted(draw(st.lists(st.integers(0, 50), min_size=n, max_size=n)))
    nodes = draw(st.lists(st.integers(0, 100), min_size=n, max_size=n))
    return [TxEvent(node_id=nd, time=t) for nd, t in zip(nodes, times)]


@settings(max_examples=150, deadline=None)
@given(_event_stream(), st.integers(min_value=1, max_value=10))
def test_property_11_window_soundness(events, window):
    det = _AllActiveDetector()
    s = StreamingScorerImpl(det, window_size=window)
    s.ingest(events)
    t = max(e.time for e in events)
    lo = t - window
    scored = s.score_window(t)
    # every scored node must have had an event within [t-window, t]
    valid_nodes = {e.node_id for e in events if lo <= e.time <= t}
    assert set(scored).issubset(valid_nodes)
    # and the detector was only asked about in-window nodes
    assert set(det.scored).issubset(valid_nodes)