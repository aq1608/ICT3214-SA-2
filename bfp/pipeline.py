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

from dataclasses import dataclass, replace
from typing import Mapping, Sequence

import numpy as np

from bfp.contracts import (
    AddressIndex,
    Attribution,
    DetectorInference,
    ForensicReport,
    GraphArtifacts,
    SplitAssignment,
)

__all__ = ["run_pipeline", "run_pipeline_on", "PipelineConfig", "load_tx_wallets"]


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
    explain_time_budget_s: float = 20.0   # per node; SubgraphX -> baseline past this
    stix_timestamp: str = "2024-01-01T00:00:00.000Z"  # fixed so reruns are byte-identical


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
    feed_context: Mapping | None = None,
    node_wallets: Mapping[int, Sequence[str]] | None = None,
    also_report: Sequence[int] = (),
) -> list[ForensicReport]:
    """Run Detect -> Attribute -> Explain -> Report on an in-memory graph.

    `detector` must already be fitted. Returns one ForensicReport per flagged
    (score >= threshold) test node, up to `cfg.max_reports`. `feed_context`
    (`bfp.attribute.load_feed_context`) adds feed families/categories so actors
    get named and ATT&CK-mapped.

    `also_report`: extra node ids (any split) that get a report whatever their
    score - e.g. the transactions that touch a CTI-listed wallet, so the
    attribution stage is shown on real data even when the detector's top alerts
    hit no feed. Their verdict still comes from their own score: a node below
    the threshold is reported as LICIT, never promoted to an alert.

    Wallets of a node: when `graph` is the *transaction* graph its node ids are
    not wallet ids, so pass `node_wallets` (tx node id -> its input/output
    addresses, e.g. from ``artifacts/wallet_tx_index.parquet``). Without it the
    node ids are assumed to BE the address index's node ids (wallet graph).
    """
    from bfp.attribute import (
        ActorClustererImpl,
        AttackMapperImpl,
        FeedMatcherImpl,
        StixExporterImpl,
        attribution_for,
    )
    from bfp.explain import ForensicReporterImpl, FundFlowTracerImpl, SubgraphXExplainer

    cfg = cfg or PipelineConfig()

    # 1) DETECT: score the test split, flag illicit
    test_ids = np.asarray(split.test_nodes, dtype=np.int64)
    scores = np.asarray(detector.score(test_ids), dtype=np.float64)
    thr = float(getattr(detector, "threshold", cfg.threshold))
    flagged_mask = scores >= thr
    flagged = test_ids[flagged_mask]
    flagged_scores = scores[flagged_mask]
    # most-suspicious first, capped
    order = np.argsort(-flagged_scores)[: cfg.max_reports]
    flagged = flagged[order]
    flagged_scores = flagged_scores[order]
    extra = np.asarray([int(n) for n in dict.fromkeys(int(n) for n in also_report)
                        if int(n) not in set(flagged.tolist())], dtype=np.int64)
    if extra.size:
        flagged = np.concatenate([flagged, extra])
        flagged_scores = np.concatenate(
            [flagged_scores, np.asarray(detector.score(extra), dtype=np.float64)])

    # 2) ATTRIBUTE (Member 5): match flagged wallets against the CTI feeds,
    #    cluster into actors, map ATT&CK. Without an address index every
    #    flagged node is honestly "unattributed".
    exporter = StixExporterImpl(cfg.stix_timestamp)
    if node_wallets is not None:
        wallets_of = {int(n): sorted(set(node_wallets.get(int(n), ()))) for n in flagged}
        # the index's node ids belong to another graph: no on-chain linking on `graph`
        link_index = None
    else:
        wk = _wallet_keys(graph, address_index)
        wallets_of = {int(n): [wk[int(n)]] for n in flagged if int(n) in wk}
        link_index = address_index
    clusters = []
    if address_index is not None:
        flagged_wallets = sorted({w for ws in wallets_of.values() for w in ws})
        hits = FeedMatcherImpl().match(flagged_wallets, address_index)
        clusterer = ActorClustererImpl(flagged=flagged_wallets, index=link_index,
                                       context=feed_context,
                                       link_on_graph=link_index is not None)
        mapper = AttackMapperImpl(feed_context)
        clusters = [replace(c, attack_techniques=mapper.map_techniques(c))
                    for c in clusterer.cluster(hits, graph)]

    # 3) EXPLAIN + 4) REPORT (offline, after detection). SubgraphX falls back
    #    to the GNNExplainer baseline by itself on failure / timeout.
    explainer = SubgraphXExplainer(time_budget_s=cfg.explain_time_budget_s, seed=cfg.seed)
    tracer = FundFlowTracerImpl()
    reporter = ForensicReporterImpl(
        risk_scores={int(n): float(s) for n, s in zip(flagged, flagged_scores)},
        threshold=thr, stix_exporter=exporter)
    reports: list[ForensicReport] = []
    for n in flagged:
        n = int(n)
        ws = wallets_of.get(n) or []
        attribution = (attribution_for(ws, clusters) if ws else
                       Attribution(actor=None, label=None, attack_techniques=[], wallets=[]))
        explanation = explainer.explain(detector, graph, n)
        flow = tracer.trace(graph, n, max_hops=cfg.max_hops)
        reports.append(reporter.render(n, attribution, explanation, flow))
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
    """node_id -> canonical wallet key, from the address index if provided.

    Only valid when `graph`'s node ids are the index's node ids (the wallet
    graph). For the transaction graph use ``load_tx_wallets`` instead.
    """
    if index is None:
        return {}
    return {int(nid): str(addr)
            for addr, nid in zip(index.canonical_address, index.node_id)}


def load_tx_wallets(path: str, node_ids=None, direction: str | None = None) -> dict[int, list[str]]:
    """Transaction node id -> its wallet addresses, from ``wallet_tx_index.parquet``
    (columns ``node_id``, ``canonical_address``, ``direction`` in/out).

    `node_ids` restricts the result (the index has ~1.3 M rows); `direction`
    keeps only "in" (sending) or "out" (receiving) wallets.
    """
    import pandas as pd

    df = pd.read_parquet(path, columns=["node_id", "canonical_address", "direction"])
    if node_ids is not None:
        df = df[df["node_id"].isin(np.asarray(list(node_ids), dtype=np.int64))]
    if direction is not None:
        df = df[df["direction"] == direction]
    df = df.dropna(subset=["canonical_address"])
    return {int(k): sorted(set(v)) for k, v in
            df.groupby("node_id")["canonical_address"].agg(list).items()}
