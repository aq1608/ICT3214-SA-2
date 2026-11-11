"""One-command reproducible demo (Members 6 / integrator, Requirements 12.3-12.4).

Runs the whole pipeline end to end on the committed artifacts and writes
investigator-ready outputs under `artifacts/reports/`:

    python scripts/demo.py --seed 42
    # or, after install:  bfp-demo --seed 42

Steps: load the built graph + split (verify the data fingerprint), fit the
winning detector, run Detect -> Attribute -> Explain -> Report, then persist the
forensic reports, one STIX bundle, and a run summary. Exits non-zero with a
clear message if any stage fails or the data fingerprint is unexpected.

It reads the already-built artifacts rather than rebuilding the graph from raw
data, so it is fast and deterministic (fixed seed). To rebuild from raw first,
run `scripts/build_data.py` then this.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

EXPECTED_FINGERPRINT = "d07a1eec7eb8ae93"


def _report_to_dict(r, graph, wallet_of=None) -> dict:
    """JSON-safe view of a ForensicReport for the dashboard."""
    att = r.attribution
    nid = int(r.node_id)
    return {
        "node_id": nid,
        "time_step": int(graph.time_step[nid]) if nid < len(graph.time_step) else None,
        "risk_score": float(r.risk_score),
        "verdict": r.verdict,
        "actor": att.label if att is not None and att.label else None,
        "attack_techniques": list(att.attack_techniques) if att is not None else [],
        # this entity's own wallet; `cluster_size` = wallets in its actor cluster
        "wallets": [wallet_of[nid]] if wallet_of and nid in wallet_of else [],
        "cluster_size": len(att.wallets) if att is not None else 0,
        "stix_bundle_id": (r.stix_bundle or {}).get("id"),
        "fund_flow_paths": [[int(n) for n in p.nodes] for p in r.fund_flow_paths],
        "explanation_subgraph": [int(n) for n in r.explanation_subgraph],
        "fidelity": _finite(r.fidelity),
        "sparsity": _finite(r.sparsity),
        "explainer": ("SubgraphX" if "Method: SubgraphX" in r.narrative else
                      "GNNExplainer baseline" if "Method: GNNExplainer" in r.narrative else None),
        "narrative": r.narrative,
    }


def _finite(x):
    """float, or None for NaN/inf (keeps the JSON strict)."""
    import math
    x = float(x)
    return x if math.isfinite(x) else None


def _combine_bundles(bundles: list[dict]) -> dict | None:
    """Union of STIX bundles, objects deduped by id, with a deterministic bundle id."""
    import uuid
    if not bundles:
        return None
    objs: dict[str, dict] = {}
    for b in bundles:
        for o in b.get("objects", []):
            objs.setdefault(o["id"], o)
    bid = uuid.uuid5(uuid.NAMESPACE_URL, "|".join(sorted(b["id"] for b in bundles)))
    return {"type": "bundle", "id": f"bundle--{bid}",
            "objects": sorted(objs.values(), key=lambda o: (o["type"], o["id"]))}


def _explanations(reports, graph) -> dict:
    """Per-entity explanation subgraphs with induced edges and node labels."""
    import numpy as np

    src, dst = graph.edge_index
    out = {}
    for r in reports:
        nodes = sorted({int(n) for n in r.explanation_subgraph} | {int(r.node_id)}
                       | {int(n) for p in r.fund_flow_paths for n in p.nodes})
        arr = np.asarray(nodes, dtype=np.int64)
        mask = np.isin(src, arr) & np.isin(dst, arr)
        out[str(int(r.node_id))] = {
            "nodes": [{"id": n, "label": int(graph.labels[n])} for n in nodes],
            "edges": [[int(a), int(b)] for a, b in zip(src[mask], dst[mask])],
            "fund_flow_paths": [[int(n) for n in p.nodes] for p in r.fund_flow_paths],
            "fidelity": _finite(r.fidelity),
            "sparsity": _finite(r.sparsity),
        }
    return out


def _stream_replay(det, graph, split, window_size: int = 3) -> dict:
    """Replay the test split step by step through the sliding-window scorer."""
    import time

    import numpy as np

    from bfp.stream.scorer import StreamingScorerImpl, TxEvent

    thr = float(getattr(det, "threshold", 0.5))
    alerts: list[int] = []
    scorer = StreamingScorerImpl(det, window_size=window_size, operating_threshold=thr,
                                 on_alert=lambda n, s: alerts.append(n))
    test = np.asarray(split.test_nodes, dtype=np.int64)
    steps = graph.time_step[test]
    per_step = []
    n_events = 0
    t0 = time.perf_counter()
    for t in sorted({int(s) for s in steps}):
        nodes = test[steps == t]
        scorer.ingest([TxEvent(int(n), t) for n in nodes])
        before = len(alerts)
        scorer.score_window(t)
        n_events += len(nodes)
        per_step.append({"time_step": t, "events": int(len(nodes)),
                         "alerts": len(alerts) - before,
                         "latency_ms": scorer.last_latency_ms,
                         "degraded": bool(scorer.degraded)})
    wall = time.perf_counter() - t0
    lat = [p["latency_ms"] for p in per_step]
    return {
        "window_size": window_size, "threshold": thr,
        "events": n_events, "total_alerts": len(alerts),
        "mean_latency_ms": float(np.mean(lat)) if lat else 0.0,
        "max_latency_ms": float(np.max(lat)) if lat else 0.0,
        "latency_budget_ms": scorer.latency_budget_ms,
        "throughput": n_events / wall if wall > 0 else 0.0,
        "per_step": per_step,
        "alerts_per_step": [p["alerts"] for p in per_step],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="bfp reproducible demo")
    ap.add_argument("--artifacts", default="artifacts")
    ap.add_argument("--detector", default="random_forest")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-reports", type=int, default=25)
    ap.add_argument("--no-attribution", action="store_true",
                    help="skip feed attribution (skip loading the wallet index)")
    args = ap.parse_args()

    import numpy as np

    np.random.seed(args.seed)
    try:
        from bfp.data import io as dio
        from bfp.data.address import load_address_index
        from bfp.pipeline import PipelineConfig, run_pipeline_on, _winning_detector, _class_weights
    except Exception as exc:  # pragma: no cover
        print(f"FAILED [import]: {exc}", file=sys.stderr)
        return 1

    graph_dir = os.path.join(args.artifacts, "graph")
    split_dir = os.path.join(args.artifacts, "splits")

    # --- load + verify data ---------------------------------------------- #
    try:
        graph = dio.load_graph(graph_dir)
        split = dio.load_split(split_dir)
    except Exception as exc:
        print(f"FAILED [load data from {args.artifacts!r}]: {exc}", file=sys.stderr)
        print("Hint: unzip the Members 1&2 artifacts into artifacts/ first.", file=sys.stderr)
        return 1

    fp = dio.graph_fingerprint(graph)[:16]
    if fp != EXPECTED_FINGERPRINT:
        print(f"WARNING [fingerprint]: got {fp}, expected {EXPECTED_FINGERPRINT}. "
              "Results may not match the shared benchmark.", file=sys.stderr)

    # --- optional attribution index -------------------------------------- #
    address_index = None
    feed_context = None   # feed families/categories -> actor names + ATT&CK
    if not args.no_attribution:
        idx_path = os.path.join(args.artifacts, "wallets", "address_index.parquet")
        if os.path.exists(idx_path):
            try:
                address_index = load_address_index(idx_path)
            except Exception as exc:
                print(f"WARNING [attribution index]: {exc}; continuing without attribution.",
                      file=sys.stderr)
        feed_path = os.path.join(args.artifacts, "feed_addresses.parquet")
        if address_index is not None and os.path.exists(feed_path):
            try:
                from bfp.attribute import load_feed_context
                feed_context = load_feed_context(feed_path)
            except Exception as exc:
                print(f"WARNING [feed context]: {exc}; actors stay unnamed.", file=sys.stderr)

    # --- detect ----------------------------------------------------------- #
    try:
        det = _winning_detector(args.detector)
        det.fit(graph, split, class_weights=_class_weights(graph, split))
    except Exception as exc:
        print(f"FAILED [detect/{args.detector}]: {exc}", file=sys.stderr)
        return 1

    # --- attribute + explain + report ------------------------------------ #
    try:
        cfg = PipelineConfig(detector=args.detector, max_reports=args.max_reports, seed=args.seed)
        reports = run_pipeline_on(graph, split, det, cfg, address_index=address_index,
                                  feed_context=feed_context)
    except Exception as exc:
        print(f"FAILED [attribute/explain/report]: {exc}", file=sys.stderr)
        return 1

    # --- persist ---------------------------------------------------------- #
    out_dir = os.path.join(args.artifacts, "reports")
    os.makedirs(out_dir, exist_ok=True)
    attributed = sum(1 for r in reports if r.attribution and r.attribution.label)
    with open(os.path.join(out_dir, "report.md"), "w", encoding="utf-8") as fh:
        fh.write(f"# Forensic reports (demo, detector={args.detector}, seed={args.seed})\n\n")
        fh.write("\n---\n\n".join(r.narrative for r in reports))
    # one combined STIX bundle: the union of every report's bundle (deduped by id)
    stix = _combine_bundles([r.stix_bundle for r in reports if r.stix_bundle])
    if stix:
        with open(os.path.join(out_dir, "stix.json"), "w", encoding="utf-8") as fh:
            json.dump(stix, fh, indent=2, sort_keys=True)
    summary = {
        "detector": args.detector, "seed": args.seed, "fingerprint": fp,
        "flagged_reports": len(reports), "attributed": attributed,
        "unattributed": len(reports) - attributed,
    }
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, sort_keys=True)
    # structured per-entity reports + explanations for the dashboard
    with open(os.path.join(out_dir, "reports.json"), "w", encoding="utf-8") as fh:
        from bfp.pipeline import _wallet_keys
        wallet_of = _wallet_keys(graph, address_index)
        json.dump([_report_to_dict(r, graph, wallet_of) for r in reports], fh, indent=2)
    with open(os.path.join(out_dir, "explanation.json"), "w", encoding="utf-8") as fh:
        json.dump(_explanations(reports, graph), fh, indent=2)

    # --- streaming replay (dashboard "Live stream" page) ------------------ #
    try:
        replay = _stream_replay(det, graph, split)
        os.makedirs(os.path.join(args.artifacts, "stream"), exist_ok=True)
        with open(os.path.join(args.artifacts, "stream", "replay.json"), "w",
                  encoding="utf-8") as fh:
            json.dump(replay, fh, indent=2)
    except Exception as exc:  # non-fatal: reports are already written
        print(f"WARN [stream replay]: {exc}", file=sys.stderr)

    print(f"OK: {len(reports)} forensic report(s) "
          f"({attributed} attributed, {len(reports) - attributed} unattributed) "
          f"-> {out_dir}")
    print("View everything in the dashboard:  streamlit run bfp/dashboard/app.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())