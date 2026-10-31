"""Fund-flow path tracing (Member 5).

Trace paths within <=max_hops; return an empty set with an explicit no-path
indication when none found. See Requirements 9.3, 9.4.
"""
from __future__ import annotations

from bfp.contracts import GraphArtifacts, Path


class FundFlowTracerImpl:
    """Trace fund-flow paths to/from a flagged node."""

    def trace(
        self, graph: GraphArtifacts, node_id: int, max_hops: int = 5
    ) -> list[Path]:
        raise NotImplementedError("bfp.explain.flow - Member 5")
