"""Unit tests for the streaming scorer (Member 6).

Covers out-of-order rejection (11.4), eviction, threshold forwarding (11.8), and
the degraded-mode transition (11.6-11.7).
"""
from __future__ import annotations

import numpy as np
import pytest

from bfp.stream import OutOfOrderError, StreamingScorerImpl, TxEvent


class _ConstDetector:
    model_id = "const"
    threshold = 0.5

    def __init__(self, value=0.9):
        self.value = value

    def score(self, node_ids):
        ids = list(node_ids)
        return np.full(len(ids), self.value, dtype=np.float64)


def test_out_of_order_rejected_state_preserved():
    s = StreamingScorerImpl(_ConstDetector(), window_size=5)
    s.ingest([TxEvent(1, 10), TxEvent(2, 11)])
    before = list(s._buffer)
    with pytest.raises(OutOfOrderError):
        s.ingest([TxEvent(3, 9)])  # earlier than clock=11
    # the valid earlier events are still buffered; clock preserved
    assert [e.node_id for e in s._buffer][:2] == [e.node_id for e in before][:2]
    assert s._clock == 11


def test_eviction_drops_stale_events():
    s = StreamingScorerImpl(_ConstDetector(), window_size=2)
    s.ingest([TxEvent(1, 1), TxEvent(2, 2), TxEvent(3, 5)])  # clock=5, lo=3
    assert all(e.time >= 3 for e in s._buffer)
    assert {e.node_id for e in s._buffer} == {3}


def test_threshold_forwarding_calls_on_alert():
    alerts = []
    s = StreamingScorerImpl(_ConstDetector(value=0.95), window_size=5,
                            operating_threshold=0.5, on_alert=lambda n, sc: alerts.append((n, sc)))
    s.ingest([TxEvent(7, 3)])
    s.score_window(3)
    assert alerts and alerts[0][0] == 7 and alerts[0][1] >= 0.5


def test_below_threshold_no_alert():
    alerts = []
    s = StreamingScorerImpl(_ConstDetector(value=0.1), window_size=5,
                            operating_threshold=0.5, on_alert=lambda n, sc: alerts.append(n))
    s.ingest([TxEvent(7, 3)])
    s.score_window(3)
    assert alerts == []


def test_degraded_mode_toggles_and_widens_interval():
    s = StreamingScorerImpl(_ConstDetector(), window_size=3, latency_budget_ms=-1)
    s.ingest([TxEvent(1, 1)])
    s.score_window(1)                 # any positive latency exceeds -1 ms budget
    assert s.degraded is True
    assert s.batch_interval == 3 * s.degraded_interval_factor


def test_invalid_window_size_raises():
    with pytest.raises(ValueError):
        StreamingScorerImpl(_ConstDetector(), window_size=0)