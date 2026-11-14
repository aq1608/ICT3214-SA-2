"""Live chain monitor: the real-time Detect -> Attribute -> Explain loop.

Composition root for the live demo (like ``bfp.pipeline``, it may import the
concrete member implementations). For every new block on the node it:

1. ingests the block into the incremental address graph (``LiveAddressGraph``);
2. streams the touched addresses through Member 6's ``StreamingScorerImpl``
   (sliding window in *blocks*, 2000 ms latency budget, degraded mode) wrapping
   the ``ChainRiskDetector``;
3. for every address above threshold: Member 5's feed matching, actor
   clustering, ATT&CK mapping, STIX 2.1 export, fund-flow tracing to
   CTI-listed addresses, and a forensic report;
4. scores itself against the simulator's ground truth (precision / recall,
   blocks-to-detect);
5. writes everything under ``artifacts/live/`` for the dashboard's
   "Live chain" page (the dashboard still never scores anything itself).

Run:  python -m bfp.chain.monitor          (or scripts/chain_monitor.py)
"""
from __future__ import annotations

import argparse
import os
import time
from dataclasses import replace
from datetime import datetime, timezone

import numpy as np

from ._io import live_path, read_json, write_json
from .detector import ChainRiskDetector
from .graph import NO_TAINT, LiveAddressGraph, canon
from .rpc import BitcoinRPC, RPCError

__all__ = ["LiveMonitor", "main"]

NON_ILLICIT_ROLES = {"exchange_deposit_receiving_illicit"}


class LiveMonitor:
    def __init__(self, rpc: BitcoinRPC, live_dir: str | None = None, window_blocks: int = 6,
                 threshold: float = 0.5, warmup_addresses: int = 40, poll_s: float = 1.0,
                 max_reports: int = 40, explorer_url: str = "",
                 log=print) -> None:
        self.rpc = rpc
        self.live_dir = live_dir
        self.window_blocks = window_blocks
        self.threshold = threshold
        self.warmup_addresses = warmup_addresses
        self.poll_s = poll_s
        self.max_reports = max_reports
        self.explorer_url = explorer_url.rstrip("/")
        self.log = log
        self._reset()

    def _reset(self) -> None:
        from bfp.stream import StreamingScorerImpl

        self.graph = LiveAddressGraph()
        self.detector = ChainRiskDetector(self.graph, threshold=self.threshold)
        self._pending_alerts: dict[int, float] = {}
        self.scorer = StreamingScorerImpl(
            self.detector, window_size=self.window_blocks, latency_budget_ms=2000,
            operating_threshold=self.threshold,
            on_alert=lambda nid, s: self._pending_alerts.__setitem__(nid, s))
        self.alerts: dict[int, dict] = {}
        self.timeline: list[dict] = []
        self.feed_entries: list[dict] = []
        self._feed_sig = None
        self.started = datetime.now(timezone.utc).isoformat(timespec="seconds")

    def _path(self, *p: str) -> str:
        return live_path(*p, root=self.live_dir)

    # ------------------------------------------------------------------ #
    # feed
    # ------------------------------------------------------------------ #
    def _load_feed(self) -> bool:
        path = self._path("demo_feed.json")
        try:
            sig = os.path.getmtime(path)
        except OSError:
            sig = None
        if sig == self._feed_sig:
            return False
        self._feed_sig = sig
        data = read_json(path, {}) or {}
        self.feed_entries = [e for e in data.get("entries", []) if e.get("address")]
        self.graph.set_listed({e["address"]: e.get("feed", "ransomwhere") for e in self.feed_entries})
        self.log(f"[monitor] CTI feed loaded: {len(self.feed_entries)} listed address(es)")
        return True

    # ------------------------------------------------------------------ #
    # block loop
    # ------------------------------------------------------------------ #
    def poll_once(self) -> int:
        tip = int(self.rpc.getblockcount())
        if tip < self.graph.height:
            self.log(f"[monitor] chain went from {self.graph.height} to {tip}: resetting")
            self._reset()
        new = 0
        for h in range(self.graph.height + 1, tip + 1):
            block = self.rpc.getblock(self.rpc.getblockhash(h), 3)
            self._on_block(block, h)
            new += 1
        if new:
            self._publish()
        elif self._load_feed():
            self.graph.recompute_taint()
            self._rescore_watchlist(self.graph.height)
            self._publish()
        return new

    def _on_block(self, block: dict, h: int) -> None:
        from bfp.stream import OutOfOrderError, TxEvent

        t0 = time.perf_counter()
        touched = self.graph.ingest_block(block, h)
        if not self._load_feed():
            self.graph.recompute_taint()
        if self.detector._iso is None and self.graph.num_nodes >= self.warmup_addresses:
            self.detector.fit_anomaly()
            self.log(f"[monitor] Isolation Forest fitted on {self.detector.fitted_on} "
                     f"warm-up addresses at height {h}")
        self._pending_alerts.clear()
        try:
            self.scorer.ingest([TxEvent(int(n), h) for n in sorted(touched)])
        except OutOfOrderError as exc:
            self.log(f"[monitor] out-of-order block rejected: {exc}")
        scores = self.scorer.score_window(h)
        self._rescore_watchlist(h)
        for nid, s in self._pending_alerts.items():
            self._raise_alert(nid, s, h)
        for nid, s in scores.items():           # keep live scores of existing alerts current
            if nid in self.alerts:
                self.alerts[nid]["score"] = round(float(s), 4)
        ms = (time.perf_counter() - t0) * 1000
        n_tx = len(block.get("tx", []))
        self.timeline.append({"height": h, "txs": n_tx, "touched": len(touched),
                              "scored": len(scores), "new_alerts": len(self._pending_alerts),
                              "latency_ms": round(ms, 2), "scorer_ms": round(self.scorer.last_latency_ms, 2),
                              "degraded": bool(self.scorer.degraded)})
        self.timeline = self.timeline[-300:]

    def _rescore_watchlist(self, h: int) -> None:
        """Addresses near the CTI feed change risk when the feed/taint changes."""
        ids = [i for i in range(self.graph.num_nodes) if self.graph.taint_hops(i) < NO_TAINT]
        if not ids:
            return
        for nid, s in zip(ids, self.detector.score(ids)):
            if s >= self.threshold:
                self._raise_alert(nid, float(s), h)
            elif nid in self.alerts:
                self.alerts[nid]["score"] = round(float(s), 4)

    def _raise_alert(self, nid: int, score: float, h: int) -> None:
        a = self.alerts.get(nid)
        if a is None:
            first_seen = self.graph.first_height(nid)
            a = self.alerts[nid] = {"node_id": nid, "address": self.graph.addresses[nid],
                                    "first_alert_height": h, "first_seen_height": first_seen,
                                    "max_score": 0.0}
            self.log(f"[monitor] ALERT h{h} {a['address'][:20]}... score {score:.3f}")
        a["score"] = round(float(score), 4)
        a["max_score"] = round(max(a["max_score"], float(score)), 4)
        a["last_alert_height"] = h

    # ------------------------------------------------------------------ #
    # attribute + explain + report for current alerts
    # ------------------------------------------------------------------ #
    def _investigate(self) -> tuple[list[dict], dict]:
        from bfp.attribute import (ActorClustererImpl, AttackMapperImpl, FeedMatcherImpl,
                                   StixExporterImpl, attribution_for, build_feed_context)
        from bfp.contracts import Attribution
        from bfp.explain import FundFlowTracerImpl, ForensicReporterImpl

        g = self.graph
        ranked = sorted(self.alerts.values(), key=lambda a: -a["max_score"])[: self.max_reports]
        if not ranked:
            return [], {}
        ga = g.to_graph_artifacts()
        index = g.address_index()
        ctx = build_feed_context(self.feed_entries)
        wallets = [a["address"] for a in ranked]
        clusters = []
        if any(k is not None for k in index.feed_key) or wallets:
            hits = FeedMatcherImpl().match(wallets, index)
            mapper = AttackMapperImpl(ctx)
            clusters = [replace(c, attack_techniques=mapper.map_techniques(c))
                        for c in ActorClustererImpl(flagged=wallets, index=index,
                                                    context=ctx).cluster(hits, ga)]
        listed_ids = [g.id_of[a] for a in g.listed if a in g.id_of]
        tracer = FundFlowTracerImpl(targets=listed_ids, include_illicit_labels=False,
                                    direction="in", max_paths=3)
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.000Z")
        exporter = StixExporterImpl(ts)
        reporter = ForensicReporterImpl(
            risk_scores={a["node_id"]: float(a["max_score"]) for a in ranked},
            threshold=self.threshold, stix_exporter=exporter,
            node_labels={i: g.addresses[i][:14] + "..." for i in range(g.num_nodes)})
        family_of = {canon(e["address"]): e.get("family") for e in self.feed_entries}
        roles = self._roles()

        out, bundle_objs = [], {}
        for a in ranked:
            nid = a["node_id"]
            attribution = attribution_for([a["address"]], clusters) or \
                Attribution(actor=None, label=None, attack_techniques=[], wallets=[])
            flow = tracer.trace(ga, nid, max_hops=8) if listed_ids else []
            expl = self.detector.explain(nid)
            report = reporter.render(nid, attribution, None, flow)
            narrative = report.narrative.replace(
                "Explanation unavailable (not computed yet - explanations run offline).",
                "Rule-level explanation below (live detector is rule + anomaly based).")
            narrative += "\n## Live explanation (logit contributions)\n" + "\n".join(
                f"- {e['rule']}: +{e['contribution']:.2f} - {e['why']}" for e in expl) + "\n"
            report = replace(report, narrative=narrative)
            hops = g.taint_hops(nid)
            linked = None
            if flow:
                src = flow[0].nodes[0]            # "in" paths run listed -> ... -> nid
                linked = {"family": family_of.get(g.addresses[src]), "hops": len(flow[0].nodes) - 1,
                          "path": [g.addresses[n] for n in flow[0].nodes]}
            for o in (report.stix_bundle or {}).get("objects", []):
                bundle_objs[o["id"]] = o
            out.append({
                **a,
                "verdict": report.verdict,
                "attribution": attribution.label,
                "actor_id": attribution.actor.actor_id if attribution.actor else None,
                "attack_techniques": list(attribution.attack_techniques),
                "stix_id": (report.stix_bundle or {}).get("id"),
                "taint_hops": None if hops == NO_TAINT else hops,
                "linked_to": linked,
                "explanation": expl,
                "features": dict(zip(_feature_names(), map(float, g.features([nid])[0]))),
                "txids": g.txids(nid)[-6:],
                "role": roles.get(a["address"]),
                "report_md": report.narrative,
            })
        bundle = {}
        if bundle_objs:
            bundle = {"type": "bundle", "id": "bundle--live-demo",
                      "objects": sorted(bundle_objs.values(), key=lambda o: o["id"])}
        return out, bundle

    def _roles(self) -> dict[str, str]:
        gt = read_json(self._path("ground_truth.json"), {}) or {}
        roles = {}
        for c in gt.get("campaigns", []):
            roles.update(c.get("roles", {}))
        return roles

    def _metrics(self, roles: dict[str, str]) -> dict:
        illicit = {a for a, r in roles.items() if r not in NON_ILLICIT_ROLES and a in self.graph.id_of}
        flagged = {a["address"] for a in self.alerts.values()}
        tp = len(illicit & flagged)
        fp = len(flagged - set(roles))
        fn = len(illicit - flagged)
        delays = [a["first_alert_height"] - a["first_seen_height"]
                  for a in self.alerts.values() if a["address"] in illicit]
        return {"illicit_addresses_on_chain": len(illicit), "flagged": len(flagged),
                "true_positives": tp, "false_positives": fp, "missed": fn,
                "precision": round(tp / (tp + fp), 3) if tp + fp else None,
                "recall": round(tp / (tp + fn), 3) if tp + fn else None,
                "mean_blocks_to_detect": round(float(np.mean(delays)), 2) if delays else None,
                "missed_roles": sorted({roles[a] for a in illicit - flagged}),
                "by_role": self._by_role(roles, flagged)}

    def _by_role(self, roles: dict[str, str], flagged: set[str]) -> dict:
        """Per laundering stage: how many addresses are on chain and how many were
        flagged. Peel hops are pooled ("peel_hop_3" -> "peel_hop")."""
        out: dict[str, dict] = {}
        for a, r in roles.items():
            if a not in self.graph.id_of:
                continue
            key = "peel_hop" if r.startswith("peel_hop") else r
            d = out.setdefault(key, {"total": 0, "flagged": 0,
                                     "illicit": key not in NON_ILLICIT_ROLES})
            d["total"] += 1
            d["flagged"] += int(a in flagged)
        return dict(sorted(out.items()))

    def _write_dataset(self, roles: dict[str, str]) -> None:
        """Export the run as a labelled dataset: one row per address (with its
        ground-truth role and the monitor's verdict) and one row per payment."""
        g = self.graph
        rows = []
        for nid in range(g.num_nodes):
            addr = g.addresses[nid]
            role = roles.get(addr)
            al = self.alerts.get(nid)
            rows.append({
                "address": addr, "first_seen_height": g.first_height(nid),
                "n_tx": len(g.txids(nid)), "role": role or "normal",
                "illicit": int(role is not None and role not in NON_ILLICIT_ROLES),
                "cti_listed": int(addr in g.listed),
                "taint_hops": "" if g.taint_hops(nid) == NO_TAINT else g.taint_hops(nid),
                "flagged": int(al is not None),
                "max_score": al["max_score"] if al else "",
                "first_alert_height": al["first_alert_height"] if al else ""})
        _write_csv(self._path("dataset_addresses.csv"), rows)
        _write_csv(self._path("dataset_payments.csv"), [
            {"src": g.addresses[a], "dst": g.addresses[b], "btc": round(v / 1e8, 8),
             "n_tx": n, "last_txid": t} for a, b, v, n, t in g.edge_list()])

    def _graph_view(self, alerts: list[dict], limit: int = 120) -> dict:
        g = self.graph
        focus = {a["node_id"] for a in alerts} | {g.id_of[a] for a in g.listed if a in g.id_of}
        keep = set(focus)
        edges = g.edge_list()
        for a, b, *_ in edges:
            if a in focus or b in focus:
                keep.update((a, b))
            if len(keep) >= limit:
                break
        score = {a["node_id"]: a["max_score"] for a in alerts}
        nodes = [{"id": i, "address": g.addresses[i], "listed": g.addresses[i] in g.listed,
                  "score": score.get(i), "taint_hops": None if g.taint_hops(i) == NO_TAINT else g.taint_hops(i)}
                 for i in sorted(keep)]
        return {"nodes": nodes,
                "edges": [{"src": a, "dst": b, "btc": round(v / 1e8, 6), "n_tx": n, "txid": t}
                          for a, b, v, n, t in edges if a in keep and b in keep]}

    def _publish(self) -> None:
        alerts, bundle = self._investigate()
        roles = self._roles()
        metrics = self._metrics(roles)
        write_json(self._path("alerts.json"), alerts)
        write_json(self._path("graph.json"), self._graph_view(alerts))
        write_json(self._path("timeline.json"), self.timeline)
        self._write_dataset(roles)
        if bundle:
            write_json(self._path("stix.json"), bundle)
        lat = [t["latency_ms"] for t in self.timeline]
        write_json(self._path("state.json"), {
            "height": self.graph.height, "addresses": self.graph.num_nodes,
            "edges": self.graph.num_edges, "transactions": self.graph.n_tx,
            "alerts": len(self.alerts), "listed": len(self.graph.listed),
            "detector": self.detector.model_id, "threshold": self.threshold,
            "window_blocks": self.window_blocks, "anomaly_fitted_on": self.detector.fitted_on,
            "degraded": bool(self.scorer.degraded),
            "mean_block_latency_ms": round(float(np.mean(lat)), 2) if lat else None,
            "max_block_latency_ms": round(float(np.max(lat)), 2) if lat else None,
            "metrics": metrics, "explorer_url": self.explorer_url, "started": self.started,
            "updated": datetime.now(timezone.utc).isoformat(timespec="seconds")})

    def run(self) -> None:
        self.rpc.wait_ready(log=self.log)
        self.log(f"[monitor] watching {self.rpc.base}; writing {self._path()}")
        while True:
            try:
                n = self.poll_once()
                if n:
                    self.log(f"[monitor] height {self.graph.height}: {self.graph.num_nodes} addresses, "
                             f"{len(self.alerts)} alert(s)")
            except (RPCError, OSError) as exc:
                self.log(f"[monitor] poll failed: {exc}")
                time.sleep(2)
            time.sleep(self.poll_s)


def _write_csv(path: str, rows: list[dict]) -> None:
    """Write a CSV atomically (temp file + replace), like write_json."""
    import csv
    import tempfile

    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path) or ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as fh:
            if rows:
                w = csv.DictWriter(fh, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _feature_names():
    from .graph import FEATURES
    return FEATURES


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="bfp live chain monitor")
    ap.add_argument("--window", type=int, default=6, help="sliding window in blocks")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--poll", type=float, default=1.0)
    ap.add_argument("--explorer-url", default=os.environ.get("BFP_EXPLORER_URL", ""),
                    help="block explorer base URL for tx links (blank = no links)")
    args = ap.parse_args(argv)
    LiveMonitor(BitcoinRPC(), window_blocks=args.window, threshold=args.threshold,
                poll_s=args.poll, explorer_url=args.explorer_url).run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
