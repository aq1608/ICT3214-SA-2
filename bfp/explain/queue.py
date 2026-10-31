"""Offline/async explanation queue (Member 5).

Enqueue within 5 ms and return immediately; run computation off the detection
thread/process; reject when the 10000-capacity queue is full; never interrupt
detection scoring. See Requirements 10.1, 10.3-10.5.
"""
from __future__ import annotations


class ExplanationQueue:
    """Bounded offline queue for explanation requests."""

    def __init__(self, capacity: int = 10000) -> None:
        self.capacity = capacity

    def enqueue(self, node_id: int) -> bool:
        """Enqueue an explanation request. Return False if the queue is full."""
        raise NotImplementedError("bfp.explain.queue.enqueue - Member 5")

    def run_worker(self) -> None:
        """Offline worker entry point that drains the queue."""
        raise NotImplementedError("bfp.explain.queue.run_worker - Member 5")
