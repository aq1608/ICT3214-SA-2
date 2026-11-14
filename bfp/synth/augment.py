"""Leak-free augmentation helpers (Member 2).

Typical use (integration script / Members 3-4 via artifacts on disk)::

    view = train_view(graph, split)          # labels outside train masked to -1
    gen = GraphSmoteGenerator(seed=42); gen.fit(view)
    n = n_for_ratio(graph, split, target_ratio=1/3)    # illicit:licit 1:3 in train
    synth = gen.generate(n)
    aug_graph, aug_split = merge(graph, split, synth, gen.last_bridge_edges)

``merge`` appends the synthetic nodes after the real ones (ids N..N+n-1), adds
their edges, and puts them in the *train* split only - val/test stay 100% real.
"""
from __future__ import annotations

import numpy as np

from bfp.contracts import GraphArtifacts, Provenance, SplitAssignment, validate_graph

__all__ = ["train_view", "n_for_ratio", "merge", "empty_synthetic"]


def train_view(graph: GraphArtifacts, split: SplitAssignment) -> GraphArtifacts:
    """Same graph, but every label outside ``split.train_nodes`` is set to -1 (unknown).

    Generators only ever learn from / interpolate between labelled nodes, so fitting
    on this view guarantees no validation/test label is used. Structure and features
    of all nodes stay visible (transductive message passing, as in Weber et al.).
    """
    y = np.full(graph.num_nodes, -1, dtype=np.int8)
    tr = np.asarray(split.train_nodes, dtype=np.int64)
    y[tr] = graph.labels[tr]
    return GraphArtifacts(
        edge_index=graph.edge_index, node_features=graph.node_features,
        time_step=graph.time_step, labels=y, node_ids=graph.node_ids,
        provenance=graph.provenance)


def n_for_ratio(graph: GraphArtifacts, split: SplitAssignment, target_ratio: float) -> int:
    """Synthetic illicit nodes needed so train illicit/licit reaches ``target_ratio``."""
    tr = np.asarray(split.train_nodes, dtype=np.int64)
    n_ill = int((graph.labels[tr] == 1).sum())
    n_lic = int((graph.labels[tr] == 0).sum())
    return max(int(np.ceil(target_ratio * n_lic)) - n_ill, 0)


def empty_synthetic(num_features: int, start_id: int = 0) -> GraphArtifacts:
    return GraphArtifacts(
        edge_index=np.zeros((2, 0), np.int64),
        node_features=np.zeros((0, num_features), np.float32),
        time_step=np.zeros(0, np.int32), labels=np.zeros(0, np.int8),
        node_ids=np.arange(start_id, start_id, dtype=np.int64),
        provenance=np.zeros(0, np.int8))


def merge(graph: GraphArtifacts, split: SplitAssignment, synth: GraphArtifacts,
          bridge_edges: np.ndarray | None = None) -> tuple[GraphArtifacts, SplitAssignment]:
    """Append synthetic nodes/edges to the real graph; add them to train only.

    ``synth.edge_index`` uses local ids (0..n-1); ``bridge_edges`` (2, B) uses global
    ids where synthetic node ``i`` is ``graph.num_nodes + i``.
    """
    if synth.num_nodes and not (synth.provenance == int(Provenance.SYNTHETIC)).all():
        raise ValueError("every merged row must be stamped SYNTHETIC")
    if synth.node_features.shape[1] != graph.node_features.shape[1]:
        raise ValueError("feature dimensionality mismatch")
    n, m = graph.num_nodes, synth.num_nodes
    parts = [graph.edge_index, synth.edge_index + n]
    if bridge_edges is not None and bridge_edges.size:
        b = np.asarray(bridge_edges, dtype=np.int64)
        if b.min() < 0 or b.max() >= n + m:
            raise ValueError("bridge edge outside [0, N+n)")
        parts.append(b)
    ei = np.unique(np.concatenate(parts, axis=1), axis=1) if sum(p.shape[1] for p in parts) \
        else np.zeros((2, 0), np.int64)
    aug = GraphArtifacts(
        edge_index=ei.astype(np.int64),
        node_features=np.vstack([graph.node_features, synth.node_features]).astype(np.float32),
        time_step=np.concatenate([graph.time_step, synth.time_step]).astype(np.int32),
        labels=np.concatenate([graph.labels, synth.labels]).astype(np.int8),
        node_ids=np.arange(n + m, dtype=np.int64),
        provenance=np.concatenate([graph.provenance, synth.provenance]).astype(np.int8))
    validate_graph(aug)
    new_ids = np.arange(n, n + m, dtype=np.int64)[synth.labels != -1]
    aug_split = SplitAssignment(
        train_nodes=np.sort(np.concatenate([split.train_nodes, new_ids])).astype(np.int64),
        val_nodes=split.val_nodes, test_nodes=split.test_nodes,
        split_rule=split.split_rule + f" | +{len(new_ids)} synthetic (train only)",
        seed=split.seed)
    return aug, aug_split
