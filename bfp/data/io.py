"""Artifact I/O for the data layer (Member 1).

The reading side is deliberately boring: every array is a plain ``.npy`` so any
package can load it with numpy alone (packages may only import
``bfp.contracts``). Integration scripts get the convenience loaders plus the
NetworkX / PyTorch Geometric converters here.

The layout written by :func:`save_graph` / :func:`save_split` is documented in
``docs/DATA.md`` section 3.
"""
from __future__ import annotations

import hashlib
import json
import os
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from bfp.contracts import GraphArtifacts, SplitAssignment

__all__ = [
    "ARRAY_DTYPES",
    "write_json",
    "array_sha256",
    "graph_fingerprint",
    "save_graph",
    "load_graph",
    "load_node_map",
    "load_feature_names",
    "load_meta",
    "save_split",
    "load_split",
    "to_networkx",
    "to_pyg",
]

# On-disk dtype of every array in graph/. The fingerprint is taken over these
# exact dtypes, so an in-memory graph and its reloaded copy always agree.
ARRAY_DTYPES: dict[str, type] = {
    "edge_index": np.int64,
    "node_features": np.float32,
    "time_step": np.int32,
    "labels": np.int8,
    "node_ids": np.int64,
    "provenance": np.int8,
}

_SPLIT_PARTS = ("train", "val", "test")


def _jsonable(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (set, frozenset)):
        return sorted(o)
    raise TypeError(f"not JSON serialisable: {type(o)!r}")


def write_json(obj, path: str) -> str:
    """Write ``obj`` as pretty, key-sorted JSON (numpy scalars allowed)."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, sort_keys=True, default=_jsonable)
        f.write("\n")
    return path


def _read_json(path: str):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def array_sha256(a: np.ndarray) -> str:
    """Hash the shape, dtype and bytes of an array."""
    a = np.ascontiguousarray(a)
    h = hashlib.sha256()
    h.update(f"{a.dtype.str}|{a.shape}|".encode())
    h.update(a.tobytes())
    return h.hexdigest()


def _canonical_arrays(graph: GraphArtifacts) -> dict[str, np.ndarray]:
    return {k: np.ascontiguousarray(getattr(graph, k), dtype=dt)
            for k, dt in ARRAY_DTYPES.items()}


def graph_fingerprint(graph: GraphArtifacts) -> str:
    """Stable digest of a graph's six arrays.

    Two builds from the same raw files produce the same fingerprint, and a
    reloaded graph matches the in-memory one it came from.
    """
    arrays = _canonical_arrays(graph)
    h = hashlib.sha256()
    for k in ARRAY_DTYPES:  # fixed order
        h.update(k.encode())
        h.update(array_sha256(arrays[k]).encode())
    return h.hexdigest()


# --------------------------------------------------------------------------- #
# graph/
# --------------------------------------------------------------------------- #
def save_graph(
    graph: GraphArtifacts,
    out_dir: str,
    node_keys: Sequence[str] | None = None,
    feature_names: Sequence[str] | None = None,
    meta: Mapping | None = None,
    side_tables: Mapping[str, pd.DataFrame] | None = None,
    write_edge_csv: bool = True,
) -> str:
    """Persist a graph under ``out_dir`` (created here, never earlier).

    ``node_keys`` are the raw ids (txId / address / clId) in node-id order; they
    become ``node_map.parquet.raw_id``. ``side_tables`` are written as
    ``<name>.parquet`` next to the arrays.
    """
    arrays = _canonical_arrays(graph)
    n = graph.num_nodes
    keys = ([str(k) for k in node_keys] if node_keys is not None
            else [str(int(i)) for i in arrays["node_ids"]])
    if len(keys) != n:
        raise ValueError(f"node_keys has {len(keys)} entries for {n} nodes")

    os.makedirs(out_dir, exist_ok=True)
    for name, a in arrays.items():
        np.save(os.path.join(out_dir, f"{name}.npy"), a)

    pd.DataFrame({
        "node_id": arrays["node_ids"],
        "raw_id": pd.array(keys, dtype="string"),
        "time_step": arrays["time_step"],
        "label": arrays["labels"],
    }).to_parquet(os.path.join(out_dir, "node_map.parquet"), index=False)

    names = (list(feature_names) if feature_names is not None
             else [f"f{i}" for i in range(graph.node_features.shape[1])])
    write_json(names, os.path.join(out_dir, "feature_names.json"))

    if write_edge_csv:
        pd.DataFrame({"src": arrays["edge_index"][0], "dst": arrays["edge_index"][1]}) \
            .to_csv(os.path.join(out_dir, "edge_list.csv"), index=False)

    for name, table in (side_tables or {}).items():
        table.to_parquet(os.path.join(out_dir, f"{name}.parquet"), index=False)

    full = dict(meta or {})
    full["array_sha256"] = {k: array_sha256(a) for k, a in arrays.items()}
    full["fingerprint"] = graph_fingerprint(graph)
    write_json(full, os.path.join(out_dir, "meta.json"))
    return out_dir


def load_graph(graph_dir: str) -> GraphArtifacts:
    """Inverse of :func:`save_graph` (arrays only)."""
    a = {k: np.load(os.path.join(graph_dir, f"{k}.npy")) for k in ARRAY_DTYPES}
    return GraphArtifacts(
        edge_index=a["edge_index"], node_features=a["node_features"],
        time_step=a["time_step"], labels=a["labels"], node_ids=a["node_ids"],
        provenance=a["provenance"])


def load_node_map(graph_dir: str) -> pd.DataFrame:
    """``node_id, raw_id, time_step, label`` in node-id order."""
    return pd.read_parquet(os.path.join(graph_dir, "node_map.parquet"))


def load_feature_names(graph_dir: str) -> list[str]:
    return list(_read_json(os.path.join(graph_dir, "feature_names.json")))


def load_meta(graph_dir: str) -> dict:
    return dict(_read_json(os.path.join(graph_dir, "meta.json")))


# --------------------------------------------------------------------------- #
# splits/
# --------------------------------------------------------------------------- #
def save_split(split: SplitAssignment, out_dir: str, report: Mapping | None = None) -> str:
    """Persist the node-id arrays plus ``split.json`` (rule, seed, SHA-256, report)."""
    arrays = {p: np.ascontiguousarray(getattr(split, f"{p}_nodes"), dtype=np.int64)
              for p in _SPLIT_PARTS}
    os.makedirs(out_dir, exist_ok=True)
    for p, a in arrays.items():
        np.save(os.path.join(out_dir, f"{p}_nodes.npy"), a)
    doc = {
        "split_rule": split.split_rule,
        "seed": int(split.seed),
        "counts": {p: int(a.size) for p, a in arrays.items()},
        "sha256": {p: array_sha256(a) for p, a in arrays.items()},
    }
    doc.update(dict(report or {}))
    write_json(doc, os.path.join(out_dir, "split.json"))
    return out_dir


def load_split(split_dir: str) -> SplitAssignment:
    doc = _read_json(os.path.join(split_dir, "split.json"))
    a = {p: np.load(os.path.join(split_dir, f"{p}_nodes.npy")) for p in _SPLIT_PARTS}
    return SplitAssignment(
        train_nodes=a["train"], val_nodes=a["val"], test_nodes=a["test"],
        split_rule=str(doc.get("split_rule", "")), seed=int(doc.get("seed", 42)))


# --------------------------------------------------------------------------- #
# converters
# --------------------------------------------------------------------------- #
def to_networkx(graph: GraphArtifacts):
    """A ``networkx.DiGraph`` with ``label``, ``time_step`` and ``provenance`` attrs."""
    import networkx as nx

    g = nx.DiGraph()
    for i in range(graph.num_nodes):
        g.add_node(int(graph.node_ids[i]), label=int(graph.labels[i]),
                   time_step=int(graph.time_step[i]),
                   provenance=int(graph.provenance[i]))
    src, dst = graph.edge_index
    g.add_edges_from(zip(src.tolist(), dst.tolist()))
    return g


def to_pyg(graph: GraphArtifacts, split: SplitAssignment | None = None):
    """A ``torch_geometric.data.Data`` with ``y`` (-1 unknown) and split masks."""
    import torch
    from torch_geometric.data import Data

    data = Data(
        x=torch.from_numpy(np.ascontiguousarray(graph.node_features, dtype=np.float32)),
        edge_index=torch.from_numpy(np.ascontiguousarray(graph.edge_index, dtype=np.int64)),
        y=torch.from_numpy(np.ascontiguousarray(graph.labels, dtype=np.int64)),
    )
    data.time_step = torch.from_numpy(np.ascontiguousarray(graph.time_step, dtype=np.int64))
    data.provenance = torch.from_numpy(np.ascontiguousarray(graph.provenance, dtype=np.int64))
    if split is not None:
        for p in _SPLIT_PARTS:
            m = torch.zeros(graph.num_nodes, dtype=torch.bool)
            ids = np.asarray(getattr(split, f"{p}_nodes"), dtype=np.int64)
            if ids.size:
                m[torch.from_numpy(ids)] = True
            setattr(data, f"{p}_mask", m)
    return data
