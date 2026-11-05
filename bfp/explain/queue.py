"""Offline/async explanation queue (Member 5).

Enqueue within 5 ms and return immediately; run computation off the detection
thread/process; reject when the 10000-capacity queue is full; never interrupt
detection scoring. See Requirements 10.1, 10.3-10.5.

``enqueue`` is a non-blocking ``put_nowait`` on a bounded queue, so detection
never waits for an explanation. The handler (typically ``explainer.explain``)
runs on a worker:

* ``executor="thread"`` (default): a daemon thread runs the handler. Simple,
  but CPU-bound pure-Python handlers share the GIL with the detector.
* ``executor="process"``: the worker thread only ships each request to a
  one-process pool and waits (releasing the GIL), so the explanation work runs
  in a separate interpreter. The handler must then be picklable (a module-level
  function or a picklable callable object).

A handler error is recorded in ``errors`` and never propagates to the caller.
"""
from __future__ import annotations

import queue
import threading
from typing import Any, Callable

_STOP = object()


class ExplanationQueue:
    """Bounded offline queue for explanation requests."""

    def __init__(
        self,
        capacity: int = 10000,
        handler: Callable[[int], Any] | None = None,
        executor: str = "thread",
    ) -> None:
        if capacity < 1:
            raise ValueError("capacity must be >= 1")
        if executor not in ("thread", "process"):
            raise ValueError("executor must be 'thread' or 'process'")
        self.capacity = capacity
        self.handler = handler
        self.executor = executor
        self.results: dict[int, Any] = {}
        self.errors: dict[int, str] = {}
        self.rejected = 0
        self._q: queue.Queue = queue.Queue(maxsize=capacity)
        self._thread: threading.Thread | None = None
        self._pool = None

    # -- detection side ---------------------------------------------------- #
    def enqueue(self, node_id: int) -> bool:
        """Enqueue an explanation request. Return False if the queue is full."""
        try:
            self._q.put_nowait(int(node_id))
            return True
        except queue.Full:
            self.rejected += 1
            return False

    def __len__(self) -> int:
        return self._q.qsize()

    # -- worker side ------------------------------------------------------- #
    def _process(self, node_id: int) -> None:
        try:
            if self._pool is not None:
                result = self._pool.submit(self.handler, node_id).result()
            else:
                result = self.handler(node_id)
            self.results[node_id] = result
        except Exception as exc:  # noqa: BLE001 - a failed explanation must not escape
            self.errors[node_id] = f"{type(exc).__name__}: {exc}"

    def _ensure_pool(self) -> None:
        if self.executor == "process" and self._pool is None:
            from concurrent.futures import ProcessPoolExecutor
            self._pool = ProcessPoolExecutor(max_workers=1)

    def run_worker(self) -> None:
        """Offline worker entry point that drains the queue."""
        if self.handler is None:
            raise RuntimeError("ExplanationQueue has no handler to run")
        self._ensure_pool()
        while True:
            try:
                item = self._q.get_nowait()
            except queue.Empty:
                return
            try:
                if item is not _STOP:
                    self._process(item)
            finally:
                self._q.task_done()

    def _loop(self) -> None:
        while True:
            item = self._q.get()
            try:
                if item is _STOP:
                    return
                self._process(item)
            finally:
                self._q.task_done()

    def start(self) -> None:
        """Run the worker continuously in a background daemon thread."""
        if self.handler is None:
            raise RuntimeError("ExplanationQueue has no handler to run")
        if self._thread is not None and self._thread.is_alive():
            return
        self._ensure_pool()
        self._thread = threading.Thread(target=self._loop, name="explanation-worker", daemon=True)
        self._thread.start()

    def join(self) -> None:
        """Block until every queued request has been processed."""
        self._q.join()

    def stop(self) -> None:
        """Finish queued work, then stop the background worker and its pool."""
        if self._thread is not None and self._thread.is_alive():
            self._q.put(_STOP)
            self._thread.join()
        self._thread = None
        if self._pool is not None:
            self._pool.shutdown()
            self._pool = None
