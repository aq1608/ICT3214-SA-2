"""Train/val/test splits with no look-ahead leakage (Member 1).

:class:`TemporalSplitterImpl` is the one every detection model uses: it cuts the
*labelled* nodes by ``time_step``, so no training node is ever newer than a
validation node and no validation node newer than a test node. Unknown-label
nodes stay in the graph for message passing but belong to no split.

:class:`SubgraphSplitterImpl` covers Elliptic2, which ships no timestamps: there
the unit of the split is the connected component (a candidate laundering
subgraph), drawn at random but stratified by label, with nodes shared between
subgraphs on opposite sides of the cut dropped.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from bfp.contracts import GraphArtifacts, LeakageError, Provenance, SplitAssignment

__all__ = [
    "SplitRule",
    "SubgraphSplitRule",
    "TemporalSplitterImpl",
    "SubgraphSplitterImpl",
]


@dataclass(frozen=True)
class SplitRule:
    """Cut points for the temporal split (by ``time_step``, inclusive upper bounds)."""

    t_train_end: int
    t_val_end: int
    seed: int = 42


@dataclass(frozen=True)
class SubgraphSplitRule:
    """Fractions for the Elliptic2 by-subgraph split (test gets the remainder)."""

    train_frac: float = 0.8
    val_frac: float = 0.1
    seed: int = 42


def _ratio(illicit: int, licit: int) -> str:
    if illicit == 0:
        return "n/a (no illicit)"
    return f"1:{licit / illicit:.1f}"


def _partition_report(graph: GraphArtifacts, ids: np.ndarray) -> dict:
    y, t = graph.labels[ids], graph.time_step[ids]
    illicit, licit = int((y == 1).sum()), int((y == 0).sum())
    return {
        "num_nodes": int(ids.size),
        "time_steps": [int(t.min()), int(t.max())] if ids.size else None,
        "illicit": illicit,
        "licit": licit,
        "illicit_to_licit": _ratio(illicit, licit),
        "illicit_share": round(illicit / ids.size, 6) if ids.size else 0.0,
        "synthetic": int((graph.provenance[ids] == int(Provenance.SYNTHETIC)).sum()),
    }


def _edge_report(graph: GraphArtifacts, parts: dict[str, np.ndarray]) -> dict:
    """Edges crossing a split boundary, and edges crossing a time step."""
    where = np.full(graph.num_nodes, -1, dtype=np.int8)
    for code, name in enumerate(("train", "val", "test")):
        where[parts[name]] = code
    src, dst = graph.edge_index
    if src.size == 0:
        return {"cross_split_labelled_edges": 0, "edges_crossing_time_steps": 0}
    both_labelled = (where[src] >= 0) & (where[dst] >= 0)
    return {
        "cross_split_labelled_edges": int((both_labelled & (where[src] != where[dst])).sum()),
        "edges_crossing_time_steps": int(
            (graph.time_step[src] != graph.time_step[dst]).sum()),
    }


def _finish(graph: GraphArtifacts, parts: dict[str, np.ndarray], rule_text: str,
            seed: int) -> tuple[SplitAssignment, dict]:
    for name, ids in parts.items():
        if ids.size == 0:
            raise LeakageError(f"the {name} partition is empty under rule {rule_text!r}")
    report = {
        "rule": rule_text,
        "seed": int(seed),
        "splits": {name: _partition_report(graph, ids) for name, ids in parts.items()},
        **_edge_report(graph, parts),
    }
    split = SplitAssignment(
        train_nodes=parts["train"], val_nodes=parts["val"], test_nodes=parts["test"],
        split_rule=rule_text, seed=int(seed))
    return split, report


class TemporalSplitterImpl:
    """Partition labelled nodes by ``time_step``.

    Implements the ``TemporalSplitter`` protocol. ``last_report`` holds the
    per-partition counts that end up in ``splits/split.json`` and the data
    report.
    """

    def __init__(self) -> None:
        self.last_report: dict = {}

    def split(self, graph: GraphArtifacts, rule: SplitRule) -> SplitAssignment:
        a, b = int(rule.t_train_end), int(rule.t_val_end)
        rule_text = f"temporal: train t<={a}, val {a + 1}..{b}, test t>{b}"
        if b <= a:
            raise LeakageError(
                f"cut points must be increasing, got t_train_end={a} >= t_val_end={b}")

        t, y = graph.time_step, graph.labels
        synthetic = graph.provenance == int(Provenance.SYNTHETIC)
        if np.any(synthetic & (t > a)):
            bad = int(np.flatnonzero(synthetic & (t > a))[0])
            raise LeakageError(
                f"synthetic node {bad} has time_step {int(t[bad])} > t_train_end={a}; "
                "synthetic rows belong to the training window only")

        labelled = y != -1
        parts = {
            "train": np.flatnonzero(labelled & (t <= a)).astype(np.int64),
            "val": np.flatnonzero(labelled & (t > a) & (t <= b)).astype(np.int64),
            "test": np.flatnonzero(labelled & (t > b)).astype(np.int64),
        }
        split, self.last_report = _finish(graph, parts, rule_text, rule.seed)
        return split


class SubgraphSplitterImpl:
    """Random, label-stratified split of Elliptic2 by connected component.

    ``membership`` is the ``node_id, ccId, ccLabel`` table the builder puts in
    ``side_tables["subgraph_membership"]``. A node that appears in subgraphs
    assigned to different partitions is excluded from all of them, so no
    structure is shared across the boundary. ``subgraph_split`` holds the ccIds
    per partition.
    """

    def __init__(self) -> None:
        self.last_report: dict = {}
        self.subgraph_split: dict[str, np.ndarray] = {}

    def split(self, graph: GraphArtifacts, rule: SubgraphSplitRule,
              membership: pd.DataFrame) -> SplitAssignment:
        missing = {"node_id", "ccId", "ccLabel"} - set(membership.columns)
        if missing:
            raise ValueError(f"membership table is missing columns: {sorted(missing)}")
        rule_text = (f"subgraph: random {rule.train_frac:.2f}/{rule.val_frac:.2f}/"
                     f"{max(1.0 - rule.train_frac - rule.val_frac, 0.0):.2f} "
                     f"stratified by ccLabel (seed {rule.seed})")

        per_cc = (membership.groupby("ccId")["ccLabel"].max().reset_index()
                  .sort_values("ccId", kind="mergesort"))
        rng = np.random.default_rng(int(rule.seed))
        assigned: dict[str, list] = {"train": [], "val": [], "test": []}
        for label in sorted(per_cc["ccLabel"].unique()):
            ids = per_cc.loc[per_cc["ccLabel"] == label, "ccId"].to_numpy()
            ids = ids[np.argsort(ids, kind="mergesort")]          # deterministic input order
            order = rng.permutation(ids.size)
            n_train = int(round(rule.train_frac * ids.size))
            n_val = int(round(rule.val_frac * ids.size))
            # Guarantee every partition gets a subgraph of this class when the
            # class is big enough; otherwise _finish reports the leak.
            if ids.size >= 3:
                n_train = min(max(n_train, 1), ids.size - 2)
                n_val = min(max(n_val, 1), ids.size - n_train - 1)
            assigned["train"].append(ids[order[:n_train]])
            assigned["val"].append(ids[order[n_train:n_train + n_val]])
            assigned["test"].append(ids[order[n_train + n_val:]])

        self.subgraph_split = {k: np.sort(np.concatenate(v)) if v else np.array([], dtype=np.int64)
                               for k, v in assigned.items()}
        part_of_cc = {}
        for name, ccs in self.subgraph_split.items():
            for cc in ccs.tolist():
                part_of_cc[cc] = name

        # a node may sit in several subgraphs; keep it only if they all agree
        m = membership.assign(_part=membership["ccId"].map(part_of_cc))
        agree = m.groupby("node_id")["_part"].nunique() == 1
        keep = m[m["node_id"].isin(agree[agree].index)]
        node_part = keep.groupby("node_id")["_part"].first()
        excluded = int((~agree).sum())

        parts = {}
        for name in ("train", "val", "test"):
            ids = node_part.index[node_part == name].to_numpy(dtype=np.int64)
            parts[name] = np.sort(ids[(ids >= 0) & (ids < graph.num_nodes)])
        split, self.last_report = _finish(graph, parts, rule_text, rule.seed)
        self.last_report["subgraphs"] = {k: int(v.size) for k, v in self.subgraph_split.items()}
        self.last_report["nodes_excluded_shared_across_splits"] = excluded
        return split
