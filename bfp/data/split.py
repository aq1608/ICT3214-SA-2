"""Temporal train/val/test split with no look-ahead leakage (Member 1)."""
from __future__ import annotations

from dataclasses import dataclass

from bfp.contracts import GraphArtifacts, SplitAssignment


@dataclass(frozen=True)
class SplitRule:
    """Cut points for the temporal split (by time_step)."""

    t_train_end: int
    t_val_end: int
    seed: int = 42


class TemporalSplitterImpl:
    """Partition labelled nodes by time_step.

    Implements the ``TemporalSplitter`` protocol. See design Algorithm 2 and
    Requirements 1.5-1.8. Raise LeakageError on bad cut points / overlap.
    """

    def split(self, graph: GraphArtifacts, rule: SplitRule) -> SplitAssignment:
        raise NotImplementedError("bfp.data.split - Member 1")
