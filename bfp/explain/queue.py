"""Offline / async explanation queue.

Keeps heavy SubgraphX work OFF the detection hot path (design Property 10,
Requirements 10.1, 10.3-10.5). `enqueue` is a non-blocking `put_nowait` onto a
bounded `queue.Queue` - it returns in microseconds and never waits for the
explainer, so detection latency is unchanged. When the queue is full
(capacity 10000 by default) the request is rejected and `enqueue` returns
False; any other failure also returns False without disturbing detection.

A background worker thread drains the queue and runs the supplied
``explain_fn(node_id)`` off the caller's thread. Nothing here is ever called
from ``DetectorInference.score`` / ``StreamingScorer.score_window``.
"""
from __future__ import annotations

import queue
import threading
from typing import Callable

__all__ = ["ExplanationQueue"]


class ExplanationQueue:
    """Bounded offline queue for explanation requests."""

    def __init__(self, capacity: int = 10000,
                 explain_fn: Callable[[int], object] | None = None) -> None:
        self.capacity = int(capacity)
        self._q: "queue.Queue[int]" = queue.Queue(maxsize=self.capacity)
        self._explain_fn = explain_fn
        self._worker: threading.Thread | None = None
        self._stop = threading.Event()
        self.results: dict[int, object] = {}
        self.rejected: int = 0

    def enqueue(self, node_id: int) -> bool:
        """Enqueue an explanation request. Non-blocking.

        Returns True if accepted; False if the queue is full (10.4) or enqueuing
        failed for any other reason (10.5). Never raises into the caller, so a
        detection loop that enqueues is never interrupted.
        """
        try:
            self._q.put_nowait(int(node_id))
            return True
        except queue.Full:
            self.rejected += 1
            return False
        except Exception:
            self.rejected += 1
            return False

    @property
    def pending(self) -> int:
        return self._q.qsize()

    def start(self) -> None:
        """Start the background worker (no-op if already running)."""
        if self._worker and self._worker.is_alive():
            return
        self._stop.clear()
        self._worker = threading.Thread(target=self.run_worker, daemon=True)
        self._worker.start()

    def stop(self, drain: bool = True) -> None:
        """Signal the worker to stop; optionally wait for the queue to drain."""
        if drain:
            self._q.join()
        self._stop.set()
        if self._worker:
            self._worker.join(timeout=5)

    def run_worker(self) -> None:
        """Offline worker entry point that drains the queue."""
        while not self._stop.is_set():
            try:
                node_id = self._q.get(timeout=0.1)
            except queue.Empty:
                continue
            try:
                if self._explain_fn is not None:
                    self.results[node_id] = self._explain_fn(node_id)
            finally:
                self._q.task_done()