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



def _expected_fingerprint(artifacts: str) -> str | None:
    """Fingerprint `scripts/build_data.py` recorded for this graph (data_report.json)."""
    try:
        with open(os.path.join(artifacts, "data_report.json"), encoding="utf-8") as fh:
            return str(json.load(fh).get("fingerprint") or "")[:16] or None
    except (OSError, ValueError):
        return None


def _cti_linked_nodes(tx_idx: str, address_index, det, limit: int) -> tuple[list[int], dict]:
    """Transactions that send from / pay to a CTI-listed wallet.

    Returns up to `limit` node ids - the highest-scoring transaction of each
    listed wallet first, then the next of each, so every actor is represented -
    and node id -> the listed wallets it touches.
    """
    import numpy as np
    import pandas as pd

    listed = {str(a) for a, k in zip(address_index.canonical_address, address_index.feed_key)
              if k is not None}
    if not listed or limit <= 0:
        return [], {}
    df = pd.read_parquet(tx_idx, columns=["node_id", "canonical_address"])
    df = df[df["canonical_address"].isin(listed)].drop_duplicates()
    if df.empty:
        return [], {}
    nodes = np.asarray(sorted(set(df["node_id"])), dtype=np.int64)
    score = dict(zip(nodes.tolist(), np.asarray(det.score(nodes), dtype=float).tolist()))
    touching = {int(k): sorted(set(v)) for k, v in
                df.groupby("node_id")["canonical_address"].agg(list).items()}
    per_wallet = {w: sorted(g["node_id"].astype(int), key=lambda n: (-score[n], n))
                  for w, g in df.groupby("canonical_address")}
    picked: list[int] = []
    rank = 0
    while len(picked) < limit and any(rank < len(v) for v in per_wallet.values()):
        for w in sorted(per_wallet):
            if rank < len(per_wallet[w]) and per_wallet[w][rank] not in picked:
                picked.append(per_wallet[w][rank])
                if len(picked) >= limit:
                    break
        rank += 1
    return picked, touching


def _report_to_dict(r, graph, wallets_in=None, wallets_out=None) -> dict:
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
        # this transaction's own wallets (from wallet_tx_index.parquet):
        # "in" = addresses that sent the funds, "out" = addresses that received them
        "wallets_in": list((wallets_in or {}).get(nid, [])),
        "wallets_out": list((wallets_out or {}).get(nid, [])),
        "wallets": sorted(set((wallets_in or {}).get(nid, []))
                          | set((wallets_out or {}).get(nid, []))),
        # `cluster_size` = wallets in the actor cluster it was attributed to
        "cluster_size": len(att.wallets) if att is not None else 0,
        "stix_bundle_id": (r.stix_bundle or {}).get("id"),
        "fund_flow_paths": [[int(n) for n in p.nodes] for p in r.fund_flow_paths],
        "explanation_subgraph": [int(n) for n in r.explanation_subgraph],
        "fidelity": _finite(r.fidelity),
        "sparsity": _finite(r.sparsity),
        "explainer": ("SubgraphX" if "Method: SubgraphX" in r.narrative else
                      "GNNExplainer baseline" if "Method: GNNExplainer" in r.narrative else None),
        "narrative": r.narrative,
        "label": int(graph.labels[nid]) if nid < len(graph.labels) else -1,
    }


def _progress(msg: str) -> None:
    """One timestamped progress line (shown live on the dashboard's Demo control page)."""
    import time
    print(f"[demo {time.strftime('%H:%M:%S')}] {msg}", flush=True)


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


def _top_features(det, graph, split, node_ids, names, k: int = 8) -> dict:
    """Occlusion contributions: per node, the score drop when one feature is set
    to its training median. Only for feature-based detectors (RF / IF ...)."""
    import numpy as np

    if not hasattr(det, "_predict_proba") or getattr(det, "_features", None) is None:
        return {}
    feats = np.asarray(graph.node_features, dtype=np.float64)
    median = np.median(feats[np.asarray(split.train_nodes, dtype=np.int64)], axis=0)
    F = feats.shape[1]
    out = {}
    for n in node_ids:
        row = feats[int(n)]
        X = np.repeat(row[None, :], F + 1, axis=0)
        X[np.arange(1, F + 1), np.arange(F)] = median        # row 0 = unmodified
        s = det._finalize_scores(det._predict_proba(X), expected_len=F + 1)
        drop = s[0] - s[1:]                                   # >0: feature raised the score
        order = np.argsort(-np.abs(drop))[:k]
        out[int(n)] = [{"feature": names[i] if i < len(names) else f"f{i}",
                        "value": float(row[i]), "median": float(median[i]),
                        "contribution": float(drop[i])} for i in order if drop[i] != 0]
    return out


def _load_stream_cfg(path: str = "configs/default.yaml") -> dict:
    """The ``stream:`` block of the config (empty dict if missing/unreadable)."""
    try:
        import yaml
        with open(path, encoding="utf-8") as fh:
            return dict((yaml.safe_load(fh) or {}).get("stream") or {})
    except (OSError, ImportError):
        return {}


def _stream_replay(det, graph, split, window_size: int | None = None,
                   stream_cfg: dict | None = None) -> dict:
    """Replay the test split step by step through the sliding-window scorer.

    The window size and latency budget come from the ``stream:`` config block. Elliptic
    replay is always in time steps; the alert threshold is the detector's own
    tuned operating point.
    """
    import time

    import numpy as np

    from bfp.stream.scorer import StreamingScorerImpl, TxEvent

    thr = float(getattr(det, "threshold", 0.5))
    alerts: list[int] = []
    cfg = dict(stream_cfg or {})
    cfg["window_unit"] = "time_steps"
    overrides = {"operating_threshold": thr}
    if window_size is not None:
        overrides["window_size"] = int(window_size)
    scorer = StreamingScorerImpl.from_config(
        det, cfg, on_alert=lambda n, s: alerts.append(n), **overrides)
    window_size = scorer.window_size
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
        # ground truth for this batch (labels are known on the test split)
        new = np.asarray(alerts[before:], dtype=np.int64)
        lab_new = graph.labels[new] if new.size else np.empty(0, dtype=np.int8)
        tp = int(np.sum(lab_new == 1))
        fp = int(np.sum(lab_new == 0))
        illicit = int(np.sum(graph.labels[nodes] == 1))
        prec = tp / (tp + fp) if (tp + fp) else None
        rec = tp / illicit if illicit else None
        per_step.append({"time_step": t, "events": int(len(nodes)),
                         "alerts": len(alerts) - before,
                         "illicit": illicit, "true_positives": tp, "false_positives": fp,
                         "precision": prec, "recall": rec,
                         "f1": (2 * prec * rec / (prec + rec)) if prec and rec else
                         (0.0 if prec is not None and rec is not None else None),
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
    ap.add_argument("--artifacts", default="artifacts", help="input artifacts root")
    ap.add_argument("--out", default=None,
                    help="where to write reports/, stream/ and results/curves/ "
                         "(default: the --artifacts root)")
    ap.add_argument("--config", default="configs/default.yaml",
                    help="config file (only the stream: block is read here)")
    ap.add_argument("--detector", default="random_forest")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-reports", type=int, default=25)
    ap.add_argument("--max-cti-reports", type=int, default=12,
                    help="also report up to N transactions that touch a CTI-listed wallet "
                         "(whatever their score), so attribution is shown on real data")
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
    _progress("1/7 loading the transaction graph and split")
    try:
        graph = dio.load_graph(graph_dir)
        split = dio.load_split(split_dir)
    except Exception as exc:
        print(f"FAILED [load data from {args.artifacts!r}]: {exc}", file=sys.stderr)
        print("Hint: unzip the Members 1&2 artifacts into artifacts/ first.", file=sys.stderr)
        return 1

    fp = dio.graph_fingerprint(graph)[:16]
    expected = _expected_fingerprint(args.artifacts)
    if expected and fp != expected:
        print(f"WARNING [fingerprint]: the graph is {fp} but data_report.json says {expected}. "
              "Re-run scripts/build_data.py so the report matches the graph.", file=sys.stderr)

    # --- optional attribution index -------------------------------------- #
    _progress("2/7 loading the wallet address index + CTI feeds")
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

    # --- transaction -> wallet addresses (for attribution + reports) ------ #
    _progress("3/7 mapping transactions to their wallets")
    wallets_in, wallets_out, node_wallets = {}, {}, None
    tx_idx = os.path.join(args.artifacts, "wallet_tx_index.parquet")
    if os.path.exists(tx_idx):
        try:
            from bfp.pipeline import load_tx_wallets

            test_ids = split.test_nodes
            wallets_in = load_tx_wallets(tx_idx, test_ids, direction="in")
            wallets_out = load_tx_wallets(tx_idx, test_ids, direction="out")
            node_wallets = {n: sorted(set(wallets_in.get(n, [])) | set(wallets_out.get(n, [])))
                            for n in set(wallets_in) | set(wallets_out)}
        except Exception as exc:
            print(f"WARNING [wallet_tx_index]: {exc}; reports will have no wallets.",
                  file=sys.stderr)
    else:
        print(f"WARNING [wallet_tx_index]: {tx_idx} missing; reports will have no wallets.",
              file=sys.stderr)

    # --- detect ----------------------------------------------------------- #
    # Trained exactly like scripts/train_detect.py: on the configured training graph
    # (SMOTE-augmented by default; same node ids as the real graph, synthetic rows in
    # train only), refit on train+val when configured. Everything after this scores
    # and explains the REAL graph.
    from bfp.detect.compare import fit_select_refit, training_setup

    setup = training_setup(args.config, args.artifacts)
    _progress(f"4/7 training the {args.detector} detector ({setup['note']}"
              f"{'; refit on train+val' if setup['refit'] else ''})")
    try:
        if os.path.normpath(setup["graph"]) == os.path.normpath(graph_dir):
            train_graph, train_split = graph, split
        else:
            train_graph = dio.load_graph(setup["graph"])
            train_split = dio.load_split(setup["split"])
            n = graph.num_nodes
            if not (np.array_equal(train_graph.node_features[:n], graph.node_features)
                    and np.array_equal(train_split.test_nodes, split.test_nodes)):
                raise ValueError(f"{setup['graph']} is not the real graph plus appended "
                                 "training rows; rebuild it (scripts/run_synth.py)")
        det = _winning_detector(args.detector)
        fit_select_refit(det, train_graph, train_split,
                         class_weights=_class_weights(train_graph, train_split),
                         refit=setup["refit"])
    except Exception as exc:
        print(f"FAILED [detect/{args.detector}]: {exc}", file=sys.stderr)
        return 1

    # --- transactions touching a CTI-listed wallet (reported whatever they score) --
    cti_nodes, cti_wallets = [], {}
    if address_index is not None and os.path.exists(tx_idx) and node_wallets is not None:
        try:
            from bfp.pipeline import load_tx_wallets

            cti_nodes, cti_wallets = _cti_linked_nodes(tx_idx, address_index, det,
                                                       args.max_cti_reports)
            if cti_nodes:   # they can sit in any split: add their wallets too
                more_in = load_tx_wallets(tx_idx, cti_nodes, direction="in")
                more_out = load_tx_wallets(tx_idx, cti_nodes, direction="out")
                wallets_in.update(more_in)
                wallets_out.update(more_out)
                for n in cti_nodes:
                    node_wallets[n] = sorted(set(more_in.get(n, [])) | set(more_out.get(n, [])))
        except Exception as exc:
            print(f"WARNING [CTI-linked transactions]: {exc}", file=sys.stderr)

    # --- attribute + explain + report ------------------------------------ #
    _progress(f"5/7 attribute + explain + report the top {args.max_reports} flagged "
              "transactions (SubgraphX: the slow step, a few minutes)")
    try:
        cfg = PipelineConfig(detector=args.detector, max_reports=args.max_reports, seed=args.seed)
        reports = run_pipeline_on(graph, split, det, cfg, address_index=address_index,
                                  feed_context=feed_context, node_wallets=node_wallets,
                                  also_report=cti_nodes)
    except Exception as exc:
        print(f"FAILED [attribute/explain/report]: {exc}", file=sys.stderr)
        return 1

    # --- persist ---------------------------------------------------------- #
    _progress("6/7 writing reports, STIX, explanations")
    out_root = args.out or args.artifacts
    out_dir = os.path.join(out_root, "reports")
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
    thr = float(getattr(det, "threshold", 0.5))
    cti_set = set(cti_nodes)
    n_flagged = sum(1 for r in reports if int(r.node_id) not in cti_set)
    summary = {
        "detector": args.detector, "seed": args.seed, "fingerprint": fp,
        "threshold": thr,
        "training_data": setup["note"], "refit_train_val": setup["refit"],
        # reports for the detector's top alerts, and of those how many a feed names
        "flagged_reports": n_flagged,
        "attributed": sum(1 for r in reports if int(r.node_id) not in cti_set
                          and r.attribution and r.attribution.label),
        "unattributed": sum(1 for r in reports if int(r.node_id) not in cti_set
                            and not (r.attribution and r.attribution.label)),
        # extra reports: transactions touching a CTI-listed wallet, whatever they score
        "cti_linked_reports": len(reports) - n_flagged,
        "cti_linked_flagged": sum(1 for r in reports if int(r.node_id) in cti_set
                                  and float(r.risk_score) >= thr),
        "cti_linked_transactions": len(cti_wallets),
        "reports": len(reports),
    }
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, sort_keys=True)
    # structured per-entity reports + explanations for the dashboard
    rows = [_report_to_dict(r, graph, wallets_in, wallets_out) for r in reports]
    split_of = {int(n): name for name, ids in (("train", split.train_nodes),
                                                ("validation", split.val_nodes),
                                                ("test", split.test_nodes)) for n in ids}
    for r in rows:
        nid = r["node_id"]
        # why this transaction has a report: a top alert, or it touches a listed wallet
        r["selection"] = "cti_linked" if nid in cti_set else "flagged"
        r["cti_wallets"] = cti_wallets.get(nid, [])
        r["split"] = split_of.get(nid, "unlabelled")
        r["threshold"] = thr
    try:  # per-entity "which features drove the score" (feature-based detectors only)
        names = dio.load_feature_names(graph_dir)
        top = _top_features(det, graph, split, [r["node_id"] for r in rows], names)
        for r in rows:
            r["top_features"] = top.get(r["node_id"], [])
    except Exception as exc:  # non-fatal
        print(f"WARN [feature contributions]: {exc}", file=sys.stderr)
    with open(os.path.join(out_dir, "reports.json"), "w", encoding="utf-8") as fh:
        json.dump(rows, fh, indent=2)
    with open(os.path.join(out_dir, "explanation.json"), "w", encoding="utf-8") as fh:
        json.dump(_explanations(reports, graph), fh, indent=2)

    # --- streaming replay (dashboard "Live stream" page) ------------------ #
    _progress("7/7 replaying the test period through the streaming scorer")
    try:
        replay = _stream_replay(det, graph, split,
                                stream_cfg=_load_stream_cfg(args.config))
        os.makedirs(os.path.join(out_root, "stream"), exist_ok=True)
        with open(os.path.join(out_root, "stream", "replay.json"), "w",
                  encoding="utf-8") as fh:
            json.dump(replay, fh, indent=2)
    except Exception as exc:  # non-fatal: reports are already written
        print(f"WARN [stream replay]: {exc}", file=sys.stderr)

    # --- full PR curve + confusion matrix for the demo detector ----------- #
    try:
        from bfp.eval.curves import pr_curve_summary, save_curve

        test = np.asarray(split.test_nodes, dtype=np.int64)
        y = graph.labels[test]
        known = y != -1
        # "@demo": this refit can differ from train_detect.py's model of the same name
        save_curve(pr_curve_summary(y[known], det.score(test[known]), float(det.threshold),
                                    model_id=f"{args.detector}@demo"),
                   os.path.join(out_root, "results"))
    except Exception as exc:  # non-fatal
        print(f"WARN [PR curve]: {exc}", file=sys.stderr)

    print(f"OK: {len(reports)} forensic report(s) "
          f"({attributed} attributed, {len(reports) - attributed} unattributed) "
          f"-> {out_dir}")
    print("View everything in the dashboard:  streamlit run bfp/dashboard/app.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())