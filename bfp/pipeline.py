"""End-to-end batch pipeline: Detect -> Attribute -> Explain -> Report.

This module is the pipeline's COMPOSITION ROOT. Unlike the member subpackages
(which import only from `bfp.contracts` so they stay decoupled), the composition
root is allowed to import the concrete implementations and wire them together -
that is its whole purpose, exactly as the design's "Example Usage" shows.

`run_pipeline` loads a built graph + split, scores nodes with a detector, flags
the illicit ones, attributes the flagged wallets against the CTI feeds, explains
each flagged node (offline), traces its fund-flow, and renders a `ForensicReport`
per flagged node. Explanation is deliberately run after detection (never on the
hot path), matching Property 10.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from bfp.contracts import (
    AddressIndex,
    Attribution,
    DetectorInference,
    ForensicReport,
    GraphArtifacts,
    SplitAssignment,
)

__all__ = ["run_pipeline", "run_pipeline_on", "PipelineConfig"]


@dataclass
class PipelineConfig:
    graph_dir: str = "artifacts/graph"
    split_dir: str = "artifacts/splits"
    wallet_index: str = "artifacts/wallets/address_index.parquet"
    detector: str = "random_forest"      # winning detector by default
    threshold: float = 0.5
    max_reports: int = 25                 # cap: forensic reports are heavy to read
    max_hops: int = 4
    seed: int = 42


def run_pipeline(raw_dir: str, config_path: str) -> list[ForensicReport]:
    """Protocol entry point. Loads artifacts under `raw_dir` and runs the flow.

    `raw_dir` is treated as the artifacts root (expects `graph/` and `splits/`
    under it); `config_path` is accepted for interface compatibility and used
    only to resolve defaults. For full control use `run_pipeline_on`.
    """
    import os

    cfg = PipelineConfig(
        graph_dir=os.path.join(raw_dir, "graph"),
        split_dir=os.path.join(raw_dir, "splits"),
    )
    from bfp.data import io as dio

    graph = dio.load_graph(cfg.graph_dir)
    split = dio.load_split(cfg.split_dir)
    detector = _winning_detector(cfg.detector)
    detector.fit(graph, split, class_weights=_class_weights(graph, split))
    return run_pipeline_on(graph, split, detector, cfg)


def run_pipeline_on(
    graph: GraphArtifacts,
    split: SplitAssignment,
    detector: DetectorInference,
    cfg: PipelineConfig | None = None,
    address_index: AddressIndex | None = None,
) -> list[ForensicReport]:
    """Run Detect -> Attribute -> Explain -> Report on an in-memory graph.

    `detector` must already be fitted. Returns one ForensicReport per flagged
    (score >= threshold) test node, up to `cfg.max_reports`.
    """
    from bfp.attribute import ActorClustererImpl, AttackMapperImpl, FeedMatcherImpl, StixExporterImpl
    from bfp.explain import ForensicReporterImpl, FundFlowTracerImpl
    from bfp.explain.explainer import explain_with_fallback

    cfg = cfg or PipelineConfig()

    # 1) DETECT: score the test split, flag illicit
    test_ids = np.asarray(split.test_nodes, dtype=np.int64)
    scores = np.asarray(detector.score(test_ids), dtype=np.float64)
    thr = getattr(detector, "threshold", cfg.threshold)
    flagged_mask = scores >= thr
    flagged = test_ids[flagged_mask]
    flagged_scores = scores[flagged_mask]
    # most-suspicious first, capped
    order = np.argsort(-flagged_scores)[: cfg.max_reports]
    flagged = flagged[order]
    flagged_scores = flagged_scores[order]

    # 2) ATTRIBUTE: match flagged wallets against the feeds (if an index is given)
    matcher = FeedMatcherImpl()
    clusterer = ActorClustererImpl()
    mapper = AttackMapperImpl()
    exporter = StixExporterImpl()

    wallet_of = _wallet_keys(graph, address_index)
    attributions: dict[int, Attribution] = {}
    if address_index is not None:
        flagged_wallets = [wallet_of[int(n)] for n in flagged if int(n) in wallet_of]
        hits = matcher.match(flagged_wallets, address_index)
        clusters = clusterer.cluster(hits, graph, unmatched_wallets=matcher.unmatched)
        wallet_to_cluster = {}
        for c in clusters:
            techs = mapper.map_techniques(c)
            c_with = type(c)(actor_id=c.actor_id, label=c.label, wallets=c.wallets,
                             attack_techniques=techs)
            for w in c.wallets:
                wallet_to_cluster[w] = c_with
        for n in flagged:
            w = wallet_of.get(int(n))
            c = wallet_to_cluster.get(w) if w else None
            if c is not None:
                attributions[int(n)] = Attribution(actor=c, label=c.label,
                                                    attack_techniques=c.attack_techniques,
                                                    wallets=c.wallets)

    # 3) EXPLAIN + 4) REPORT (offline, after detection)
    tracer = FundFlowTracerImpl()
    reporter = ForensicReporterImpl()
    reports: list[ForensicReport] = []
    for n, s in zip(flagged, flagged_scores):
        n = int(n)
        attribution = attributions.get(n) or Attribution(actor=None, label=None,
                                                          attack_techniques=[], wallets=[])
        explanation = explain_with_fallback(detector, graph, n)
        flow = tracer.trace(graph, n, max_hops=cfg.max_hops)
        stix = None
        if attribution.actor is not None and attribution.actor.wallets:
            try:
                stix = exporter.export(attribution.actor, attribution.actor.wallets)
            except Exception:
                stix = None
        reports.append(reporter.render(n, attribution, explanation, flow,
                                       risk_score=float(s), threshold=float(thr),
                                       stix_bundle=stix))
    return reports


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _winning_detector(name: str) -> DetectorInference:
    from bfp.detect import (
        GraphSageDetector,
        IsolationForestDetector,
        RandomForestDetector,
        SubgraphContrastiveDetector,
        TemporalGnnDetector,
    )
    factories = {
        "random_forest": RandomForestDetector,
        "isolation_forest": IsolationForestDetector,
        "graphsage": GraphSageDetector,
        "temporal_gnn": TemporalGnnDetector,
        "subgraph_contrastive": SubgraphContrastiveDetector,
    }
    det = factories[name]()
    det.model_id = name
    return det


def _class_weights(graph: GraphArtifacts, split: SplitAssignment) -> np.ndarray:
    y = graph.labels[np.asarray(split.train_nodes, dtype=np.int64)]
    y = y[y != -1]
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    pw = (n_neg / n_pos) if n_pos else 1.0
    return np.array([1.0, pw], dtype=np.float32)


def _wallet_keys(graph: GraphArtifacts, index: AddressIndex | None) -> dict[int, str]:
    """node_id -> canonical wallet key, from the address index if provided."""
    if index is None:
        return {}
    return {int(nid): str(addr)
            for addr, nid in zip(index.canonical_address, index.node_id)}