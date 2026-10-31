"""Frozen data models shared across the pipeline.

These dataclasses are the on-disk / in-memory contract between members. They
carry no business logic. Import from ``bfp.contracts``.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class GraphArtifacts:
    """The processed wallet-transaction graph (Member 1 output).

    Shapes:
        edge_index:    (2, E) int64 - source/dest node ids
        node_features: (N, F) float32
        time_step:     (N,)  int32  - temporal ordering key
        labels:        (N,)  int8   - 0 licit, 1 illicit, -1 unknown
        node_ids:      (N,)  int64  - canonical node-id order (0..N-1)
        provenance:    (N,)  int8   - Provenance {0 REAL, 1 SYNTHETIC}
    """

    edge_index: np.ndarray
    node_features: np.ndarray
    time_step: np.ndarray
    labels: np.ndarray
    node_ids: np.ndarray
    provenance: np.ndarray

    @property
    def num_nodes(self) -> int:
        return int(self.node_ids.shape[0])

    @property
    def num_edges(self) -> int:
        return int(self.edge_index.shape[1])


@dataclass(frozen=True)
class AddressIndex:
    """Canonical address <-> node-id <-> (optional) feed-key map (Member 1)."""

    canonical_address: np.ndarray  # str[]
    node_id: np.ndarray            # int64[]
    feed_key: np.ndarray           # object[] of str | None


@dataclass(frozen=True)
class SplitAssignment:
    """Train/val/test node partition produced by the Temporal_Splitter."""

    train_nodes: np.ndarray
    val_nodes: np.ndarray
    test_nodes: np.ndarray
    split_rule: str
    seed: int


@dataclass(frozen=True)
class NodeFeatures:
    """Optional standalone feature container (node id -> feature row)."""

    node_ids: np.ndarray
    features: np.ndarray


@dataclass(frozen=True)
class FeedHit:
    """A wallet matched against a CTI feed (Member 5)."""

    wallet: str
    feed: str       # "ofac" | "ransomwhere" | "cryptoscamdb"
    feed_key: str


@dataclass(frozen=True)
class ActorCluster:
    """A cluster of wallets attributed to an actor/campaign (Member 5).

    ``label is None`` is the honest "unattributed" outcome.
    """

    actor_id: str
    label: str | None
    wallets: list[str] = field(default_factory=list)
    attack_techniques: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class Attribution:
    """Attribution verdict surfaced for a flagged node (Member 5)."""

    actor: ActorCluster | None
    label: str | None
    attack_techniques: list[str] = field(default_factory=list)
    wallets: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class Explanation:
    """SubgraphX / GNNExplainer output for a flagged node (Member 5)."""

    subgraph: list[int]
    fidelity: float
    sparsity: float
    used_primary_explainer: bool = True


@dataclass(frozen=True)
class Path:
    """A traced fund-flow path: an ordered list of node ids (Member 5)."""

    nodes: list[int]


@dataclass(frozen=True)
class ForensicReport:
    """Investigator-ready forensic report (Member 5)."""

    node_id: int
    risk_score: float
    verdict: str                 # "ILLICIT" | "LICIT"
    attribution: Attribution
    stix_bundle: dict
    fund_flow_paths: list[Path]
    explanation_subgraph: list[int]
    fidelity: float
    sparsity: float
    narrative: str
