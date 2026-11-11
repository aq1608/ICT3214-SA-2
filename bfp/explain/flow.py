"""Fund-flow path tracing (Member 5).

Trace paths within <=max_hops; return an empty set with an explicit no-path
indication when none found. See Requirements 9.3, 9.4.

From the flagged node, a BFS follows payment edges forward (where the funds
went) and backward (where they came from). A path is reported to every
*target* reached - by default the nodes labelled illicit, plus any extra
targets given (e.g. feed-listed wallets). Each path is the shortest one, is
simple, follows real edges, and is ordered in the direction money moved:
``[source, ..., flagged]`` for inflows, ``[flagged, ..., destination]`` for
outflows. After :meth:`trace`, ``last_status`` is ``"ok"`` or ``"no-path"``.
"""
from __future__ import annotations

from typing import Iterable

import numpy as np

from bfp.contracts import GraphArtifacts, Path

from ._graph import adjacency, bfs_tree

NO_PATH = "no-path"


class FundFlowTracerImpl:
    """Trace fund-flow paths to/from a flagged node.

    Args:
        targets: extra node ids worth reaching (feed-listed wallets, ...).
        include_illicit_labels: also target every node labelled illicit.
        direction: ``"out"``, ``"in"`` or ``"both"``.
        max_paths: cap on returned paths (shortest first).
    """

    def __init__(
        self,
        targets: Iterable[int] | None = None,
        include_illicit_labels: bool = True,
        direction: str = "both",
        max_paths: int = 20,
    ) -> None:
        if direction not in ("in", "out", "both"):
            raise ValueError("direction must be 'in', 'out' or 'both'")
        self.targets = frozenset(int(t) for t in targets) if targets is not None else frozenset()
        self.include_illicit_labels = include_illicit_labels
        self.direction = direction
        self.max_paths = max_paths
        self.last_status = NO_PATH
        self.last_reason = ""

    def trace(
        self, graph: GraphArtifacts, node_id: int, max_hops: int = 5
    ) -> list[Path]:
        node_id = int(node_id)
        if not 0 <= node_id < graph.num_nodes:
            raise ValueError(f"node id {node_id} outside [0, {graph.num_nodes})")
        if max_hops < 1:
            raise ValueError("max_hops must be >= 1")

        is_target = np.zeros(graph.num_nodes, dtype=bool)
        if self.include_illicit_labels:
            is_target |= np.asarray(graph.labels) == 1
        if self.targets:
            ids = np.fromiter((t for t in self.targets if 0 <= t < graph.num_nodes), dtype=np.int64)
            is_target[ids] = True
        is_target[node_id] = False

        adj = adjacency(graph)
        found: list[list[int]] = []
        for direction, csr in (("out", adj.out), ("in", adj.inc)):
            if self.direction not in (direction, "both"):
                continue
            parent, layers = bfs_tree(csr, node_id, max_hops, graph.num_nodes)
            for layer in layers[1:]:
                for t in layer[is_target[layer]].tolist():
                    chain = [t]
                    while parent[chain[-1]] != -1:
                        chain.append(parent[chain[-1]])
                    # chain runs target -> ... -> node_id
                    found.append(chain[::-1] if direction == "out" else chain)

        found.sort(key=lambda p: (len(p), p))
        paths = [Path(nodes=p) for p in found[: self.max_paths]]
        if paths:
            self.last_status, self.last_reason = "ok", ""
        else:
            self.last_status = NO_PATH
            self.last_reason = (f"no illicit-labelled or target node within {max_hops} hops "
                                f"({self.direction} direction)")
        return paths
