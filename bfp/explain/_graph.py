"""Graph helpers for the explain package (Member 5): CSR adjacency, BFS, subgraphs.

Plain numpy so they scale to the 822k-node / 2.8M-edge wallet graph without
networkx. Adjacency is cached per ``edge_index`` array (held by reference, so
the cache can never be confused by a recycled ``id``).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from bfp.contracts import GraphArtifacts


@dataclass(frozen=True)
class Csr:
    indptr: np.ndarray
    indices: np.ndarray

    def neighbours(self, v: int) -> np.ndarray:
        return self.indices[self.indptr[v]:self.indptr[v + 1]]


def _csr(src: np.ndarray, dst: np.ndarray, n: int) -> Csr:
    order = np.lexsort((dst, src))
    counts = np.bincount(src, minlength=n)
    indptr = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(counts, out=indptr[1:])
    return Csr(indptr, np.ascontiguousarray(dst[order], dtype=np.int64))


@dataclass(frozen=True)
class Adjacency:
    out: Csr   # src -> dst (where funds went)
    inc: Csr   # dst -> src (where funds came from)
    und: Csr   # both directions, de-duplicated


_cache: list = [None, None]  # [edge_index array, Adjacency]


def adjacency(graph: GraphArtifacts) -> Adjacency:
    ei = graph.edge_index
    if _cache[0] is ei:
        return _cache[1]
    n = graph.num_nodes
    src = np.asarray(ei[0], dtype=np.int64)
    dst = np.asarray(ei[1], dtype=np.int64)
    us = np.concatenate([src, dst])
    ud = np.concatenate([dst, src])
    keep = us != ud
    pairs = np.unique(np.stack([us[keep], ud[keep]]), axis=1) if keep.any() else np.zeros((2, 0), np.int64)
    adj = Adjacency(_csr(src, dst, n), _csr(dst, src, n), _csr(pairs[0], pairs[1], n))
    _cache[0], _cache[1] = ei, adj
    return adj


def expand(csr: Csr, frontier: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """All (parent, neighbour) pairs out of ``frontier``, vectorised."""
    starts = csr.indptr[frontier]
    counts = csr.indptr[frontier + 1] - starts
    total = int(counts.sum())
    if total == 0:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    parents = np.repeat(frontier, counts)
    offsets = np.arange(total) - np.repeat(np.cumsum(counts) - counts, counts)
    return parents, csr.indices[np.repeat(starts, counts) + offsets]


def bfs_tree(csr: Csr, root: int, max_hops: int, n: int) -> tuple[dict[int, int], list[np.ndarray]]:
    """Shortest-path parents ``{node: parent}`` within ``max_hops``, plus BFS layers."""
    parent = {root: -1}
    layers = [np.array([root], dtype=np.int64)]
    seen = np.zeros(n, dtype=bool)
    seen[root] = True
    frontier = layers[0]
    for _ in range(max_hops):
        par, nbr = expand(csr, frontier)
        if not len(nbr):
            break
        fresh = ~seen[nbr]
        par, nbr = par[fresh], nbr[fresh]
        nbr, first = np.unique(nbr, return_index=True)  # one parent each, lowest id first
        par = par[first]
        if not len(nbr):
            break
        seen[nbr] = True
        parent.update(zip(nbr.tolist(), par.tolist()))
        layers.append(nbr)
        frontier = nbr
    return parent, layers


def computation_graph(graph: GraphArtifacts, node_id: int, num_hops: int, max_nodes: int) -> np.ndarray:
    """The target's ``num_hops`` undirected neighbourhood, nearest first, capped.

    Truncating a BFS ordering keeps it connected: every node's BFS parent comes
    earlier in the order.
    """
    adj = adjacency(graph)
    _, layers = bfs_tree(adj.und, int(node_id), num_hops, graph.num_nodes)
    order = np.concatenate(layers)
    return order[:max_nodes]


def induced_edges(graph: GraphArtifacts, nodes: np.ndarray) -> np.ndarray:
    """Edges of ``graph`` with both ends in ``nodes``, relabelled to positions in ``nodes``."""
    pos = np.full(graph.num_nodes, -1, dtype=np.int64)
    pos[nodes] = np.arange(len(nodes))
    adj = adjacency(graph)
    par, nbr = expand(adj.out, np.asarray(nodes, dtype=np.int64))
    keep = pos[nbr] >= 0
    return np.stack([pos[par[keep]], pos[nbr[keep]]]) if keep.any() else np.zeros((2, 0), np.int64)


def component_of(local_edges: np.ndarray, members: frozenset[int], root: int) -> frozenset[int]:
    """Undirected connected component of ``root`` within ``members`` (local ids)."""
    nbrs: dict[int, list[int]] = {}
    for a, b in local_edges.T.tolist():
        if a in members and b in members:
            nbrs.setdefault(a, []).append(b)
            nbrs.setdefault(b, []).append(a)
    seen = {root}
    stack = [root]
    while stack:
        v = stack.pop()
        for u in nbrs.get(v, ()):
            if u not in seen:
                seen.add(u)
                stack.append(u)
    return frozenset(seen)


def is_connected(graph: GraphArtifacts, nodes: list[int]) -> bool:
    if len(nodes) <= 1:
        return True
    arr = np.asarray(sorted(set(nodes)), dtype=np.int64)
    local = induced_edges(graph, arr)
    return len(component_of(local, frozenset(range(len(arr))), 0)) == len(arr)
