"""Typed interfaces (Protocols) every component implements.

These decouple members: a package depends only on these Protocols and the
data models, never on another member''s concrete classes. Import from
``bfp.contracts``.
"""
from __future__ import annotations

from typing import Mapping, Protocol, Sequence, runtime_checkable

import numpy as np

from .metrics import EvaluationResult
from .schema import (
    ActorCluster,
    AddressIndex,
    Attribution,
    Explanation,
    FeedHit,
    ForensicReport,
    GraphArtifacts,
    Path,
    SplitAssignment,
)


@runtime_checkable
class DetectorInference(Protocol):
    """The documented winning-detector contract (Members 3&4 -> 5&6)."""

    def score(self, node_ids: Sequence[int]) -> np.ndarray:
        """Return P(illicit) in [0, 1] for each node id, in input order."""
        ...

    def score_graph(self, graph: GraphArtifacts) -> np.ndarray:
        """Return P(illicit) in [0, 1] for every node in the graph."""
        ...

    @property
    def model_id(self) -> str: ...

    @property
    def threshold(self) -> float: ...


# ----- Member 1: data -----
class GraphBuilder(Protocol):
    def build(self, raw_dir: str, cfg: object) -> GraphArtifacts: ...


class TemporalSplitter(Protocol):
    def split(self, graph: GraphArtifacts, rule: object) -> SplitAssignment: ...


class AddressCanonicalizer(Protocol):
    def canonicalize(self, address: str) -> str: ...
    def build_index(
        self, graph: GraphArtifacts, feeds: Mapping[str, Sequence[str]]
    ) -> AddressIndex: ...


# ----- Member 2: synth -----
class Generator(Protocol):
    name: str

    def fit(self, train: GraphArtifacts) -> None: ...
    def generate(self, n: int) -> GraphArtifacts: ...


class DistributionValidator(Protocol):
    def mmd(self, real: np.ndarray, synth: np.ndarray) -> float: ...
    def wasserstein1(self, real: np.ndarray, synth: np.ndarray) -> float: ...


# ----- Members 3 & 4: detect -----
class Detector(DetectorInference, Protocol):
    def fit(
        self,
        train: GraphArtifacts,
        split: SplitAssignment,
        class_weights: np.ndarray | None = None,
    ) -> None: ...
    def save(self, path: str) -> None: ...
    @classmethod
    def load(cls, path: str) -> "Detector": ...


# ----- Member 6: eval -----
class Evaluator(Protocol):
    def evaluate(self, y_true: np.ndarray, y_score: np.ndarray) -> EvaluationResult: ...


# ----- Member 5: attribute -----
class FeedMatcher(Protocol):
    def match(
        self, wallets: Sequence[str], index: AddressIndex
    ) -> list[FeedHit]: ...


class ActorClusterer(Protocol):
    def cluster(
        self, hits: Sequence[FeedHit], graph: GraphArtifacts
    ) -> list[ActorCluster]: ...


class AttackMapper(Protocol):
    def map_techniques(self, actor: ActorCluster) -> list[str]: ...


class StixExporter(Protocol):
    def export(self, actor: ActorCluster, wallets: Sequence[str]) -> dict: ...


# ----- Member 5: explain -----
class Explainer(Protocol):
    def explain(
        self, detector: DetectorInference, graph: GraphArtifacts, node_id: int
    ) -> Explanation: ...


class FundFlowTracer(Protocol):
    def trace(
        self, graph: GraphArtifacts, node_id: int, max_hops: int
    ) -> list[Path]: ...


class ForensicReporter(Protocol):
    def render(
        self,
        node_id: int,
        attribution: Attribution,
        explanation: Explanation,
        flow: list[Path],
    ) -> ForensicReport: ...


# ----- Member 6: stream -----
class StreamingScorer(Protocol):
    def ingest(self, events: Sequence[object]) -> None: ...
    def score_window(self, t: int) -> Mapping[int, float]: ...
