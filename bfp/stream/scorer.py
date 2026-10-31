"""Streaming sliding-window scorer (Member 6).

Sliding-window index-batching over PyG-Temporal. Score only nodes with time in
[t-window.size, t] (design Property 11); ingest in non-decreasing time order;
reject out-of-order events; score incrementally within a 2000 ms budget with a
degraded-mode fallback; forward above-threshold wallets to the Feed_Matcher.
See design Algorithm 6 and Requirements 11.1-11.8.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence


@dataclass(frozen=True)
class TxEvent:
    """A single streamed transaction event."""

    node_id: int
    time: int


class StreamingScorerImpl:
    """Incrementally score a sliding window of transaction events."""

    def __init__(
        self,
        detector,
        window_size: int = 3600,
        latency_budget_ms: int = 2000,
        operating_threshold: float = 0.5,
    ) -> None:
        self.detector = detector
        self.window_size = window_size
        self.latency_budget_ms = latency_budget_ms
        self.operating_threshold = operating_threshold

    def ingest(self, events: Sequence[TxEvent]) -> None:
        """Append events (non-decreasing time); evict older than the window."""
        raise NotImplementedError("bfp.stream.scorer.ingest - Member 6")

    def score_window(self, t: int) -> Mapping[int, float]:
        """Incrementally score the current window at time t."""
        raise NotImplementedError("bfp.stream.scorer.score_window - Member 6")
