"""Fund-flow path tracing.

Traces directed fund-flow paths starting at a flagged node, following graph
edges up to ``max_hops`` (default 5, Requirement 9.3). Returns a list of
`Path` objects (each an ordered list of node ids). When the node has no
outgoing flow, returns an empty list and sets ``last_no_path = True`` as the
explicit "no path found" indication (Requirement 9.4).

Depth-first enumeration with a visited-set guard so cycles can't loop forever;
the number of returned paths is capped (``max_paths``) to keep reports
readable.
"""
from __future__ import annotations

from bfp.contracts import GraphArtifacts, Path

__all__ = ["FundFlowTracerImpl"]


class FundFlowTracerImpl:
    """Trace fund-flow paths out of a flagged node."""

    def __init__(self, max_paths: int = 20) -> None:
        self.max_paths = max_paths
        self.last_no_path: bool = False

    def trace(self, graph: GraphArtifacts, node_id: int, max_hops: int = 5) -> list[Path]:
        src, dst = graph.edge_index
        out_adj: dict[int, list[int]] = {}
        for a, b in zip(src.tolist(), dst.tolist()):
            out_adj.setdefault(a, []).append(b)

        start = int(node_id)
        paths: list[Path] = []

        def dfs(current: int, trail: list[int], visited: set[int]) -> None:
            if len(paths) >= self.max_paths:
                return
            successors = out_adj.get(current, [])
            # terminal (no outgoing edge) or hop budget reached -> record a path
            if not successors or len(trail) - 1 >= max_hops:
                if len(trail) > 1:                       # a single node is not a flow
                    paths.append(Path(nodes=list(trail)))
                return
            extended = False
            for nxt in successors:
                if nxt in visited:                       # don't revisit (cycle guard)
                    continue
                extended = True
                dfs(nxt, trail + [nxt], visited | {nxt})
                if len(paths) >= self.max_paths:
                    break
            if not extended and len(trail) > 1:
                paths.append(Path(nodes=list(trail)))

        dfs(start, [start], {start})
        self.last_no_path = len(paths) == 0
        return paths