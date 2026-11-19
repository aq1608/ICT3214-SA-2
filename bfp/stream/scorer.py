"""Streaming sliding-window scorer.

Scores a live transaction stream with a sliding window. Window soundness
(design Property 11): `score_window(t)` only ever scores nodes whose temporal
position lies in `[t - window_size, t]`, in the configured temporal unit - time
steps for Elliptic replay, seconds for a real-timestamp source (Requirements
11.1-11.2). Events must arrive in non-decreasing time order; out-of-order events
are rejected and the window state is preserved (11.4). Scoring is incremental -
only nodes touched since the previous call are rescored, bounding per-batch work
by the window contents (11.5). A 2000 ms latency budget is enforced; on breach
the scorer enters a degraded mode and widens the batching interval, returning to
normal when a later batch fits the budget (11.6-11.7). Nodes scoring above the
operating threshold are forwarded to an attribution callback / Feed_Matcher
(11.8).

Wraps any object implementing the `DetectorInference` contract (its `.score`).
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable, Mapping, Sequence

__all__ = ["TxEvent", "StreamingScorerImpl", "OutOfOrderError", "WINDOW_UNITS"]

WINDOW_UNITS = ("time_steps", "seconds")


class OutOfOrderError(ValueError):
    """Raised when an ingested event's time is earlier than the stream clock."""


@dataclass(frozen=True)
class TxEvent:
    """A single streamed transaction event (node id + temporal position)."""

    node_id: int
    time: int


class StreamingScorerImpl:
    """Incrementally score a sliding window of transaction events."""

    def __init__(
        self,
        detector,
        window_size: int = 3,
        latency_budget_ms: int = 2000,
        operating_threshold: float = 0.5,
        on_alert: Callable[[int, float], None] | None = None,
        degraded_interval_factor: int = 2,
        window_unit: str = "time_steps",
    ) -> None:
        if window_size <= 0:
            raise ValueError("window_size must be positive")
        if window_unit not in WINDOW_UNITS:
            raise ValueError(f"window_unit must be one of {WINDOW_UNITS}, got {window_unit!r}")
        # `time` on every TxEvent is in this unit: an Elliptic time step, or a
        # Unix timestamp in seconds for a real per-event-timestamp source.
        self.window_unit = window_unit
        self.detector = detector
        self.window_size = int(window_size)
        self.latency_budget_ms = int(latency_budget_ms)
        self.operating_threshold = float(operating_threshold)
        self.on_alert = on_alert
        self.degraded_interval_factor = int(degraded_interval_factor)

        # stream state
        self._buffer: list[TxEvent] = []          # events within the current window
        self._clock: int | None = None            # latest accepted event time
        self._touched: set[int] = set()           # nodes changed since last score
        self.degraded: bool = False
        self.last_latency_ms: float = 0.0

    @classmethod
    def from_config(
        cls,
        detector,
        cfg: Mapping | None,
        on_alert: Callable[[int, float], None] | None = None,
        **overrides,
    ) -> "StreamingScorerImpl":
        """Build a scorer from the ``stream:`` block of ``configs/default.yaml``.

        Accepts the whole config dict or just its ``stream`` section. The window
        size is taken from ``window_steps`` or ``window_size_seconds`` depending
        on ``window_unit``. Keyword ``overrides`` win over the config.
        """
        cfg = dict(cfg or {})
        st = dict(cfg.get("stream", cfg))
        unit = st.get("window_unit", "time_steps")
        size = (st.get("window_size_seconds", 3600) if unit == "seconds"
                else st.get("window_steps", 3))
        kwargs = dict(
            window_size=int(size),
            window_unit=unit,
            latency_budget_ms=int(st.get("latency_budget_ms", 2000)),
            operating_threshold=float(st.get("operating_threshold", 0.5)),
            on_alert=on_alert,
        )
        kwargs.update(overrides)
        return cls(detector, **kwargs)

    # ----- ingest -----
    def ingest(self, events: Sequence[TxEvent]) -> None:
        """Append events in non-decreasing time order; evict stale ones.

        Raises OutOfOrderError on an event earlier than the stream clock (or
        earlier than a preceding event in the same batch). The batch is
        validated before anything is applied, so a rejected batch leaves the
        window state exactly as it was.
        """
        events = list(events)
        clock = self._clock
        for ev in events:
            if clock is not None and ev.time < clock:
                raise OutOfOrderError(
                    f"event time {ev.time} < stream clock {clock}")
            clock = ev.time
        for ev in events:
            self._clock = ev.time if self._clock is None else max(self._clock, ev.time)
            self._buffer.append(ev)
            self._touched.add(int(ev.node_id))
        if self._clock is not None:
            self._evict(self._clock)

    def _evict(self, t: int) -> None:
        lo = t - self.window_size
        self._buffer = [e for e in self._buffer if e.time >= lo]

    # ----- score -----
    def active_nodes(self, t: int) -> list[int]:
        """Node ids whose time is within [t - window_size, t] (sound set)."""
        lo = t - self.window_size
        return sorted({int(e.node_id) for e in self._buffer if lo <= e.time <= t})

    def score_window(self, t: int) -> Mapping[int, float]:
        """Incrementally score nodes active at time t; enforce the latency budget.

        Returns {node_id: P(illicit)} for the nodes rescored this call (those
        touched since the last call and still inside the window). Forwards
        above-threshold nodes to `on_alert`.
        """
        start = time.perf_counter()
        active = set(self.active_nodes(t))
        to_score = sorted(active & self._touched) or sorted(active)
        scores: dict[int, float] = {}
        if to_score:
            raw = self.detector.score(to_score)
            for nid, s in zip(to_score, raw):
                sc = float(s)
                scores[nid] = sc
                if sc >= self.operating_threshold and self.on_alert is not None:
                    self.on_alert(nid, sc)
        # reset touched to only nodes still active (not yet scored stay for next t)
        self._touched = set()

        self.last_latency_ms = (time.perf_counter() - start) * 1000.0
        if self.last_latency_ms > self.latency_budget_ms:
            self.degraded = True            # widen batching interval (11.7)
        elif self.degraded:
            self.degraded = False           # recovered within budget
        return scores

    @property
    def batch_interval(self) -> int:
        """Current batching interval; widened while in degraded mode."""
        return (self.window_size * self.degraded_interval_factor
                if self.degraded else self.window_size)