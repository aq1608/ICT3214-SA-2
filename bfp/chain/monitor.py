"""Live chain monitor: the real-time Detect -> Attribute -> Explain loop.

Composition root for the live demo (like ``bfp.pipeline``, it may import the
concrete member implementations). For every new block on the node it:

1. ingests the block into the incremental address graph (``LiveAddressGraph``);
2. streams the touched addresses through Member 6's ``StreamingScorerImpl``
   (sliding window in *blocks*, 2000 ms latency budget, degraded mode) wrapping
   the ``ChainRiskDetector`` (rules + anomaly), and - when a trained model is
   present (``artifacts/checkpoints/chain_model.pkl``, written by
   ``scripts/train_chain_detector.py``) - scores the same addresses with the
   ``LearnedChainDetector``. An address is alerted when either detector crosses
   its threshold, and every alert records which one(s) fired;
3. for every address above threshold: Member 5's feed matching, actor
   clustering, ATT&CK mapping, STIX 2.1 export, fund-flow tracing to
   CTI-listed addresses, and a forensic report;
4. scores itself against the simulator's ground truth (precision / recall,
   blocks-to-detect);
5. writes everything under ``artifacts/live/`` for the dashboard's
   "Live chain" page (the dashboard still never scores anything itself),
   including the run as a labelled dataset: one row per address, one per
   payment, and one per (address, block) **snapshot** with the features exactly
   as they were when scored - the training data for the next trained model.

``feed_delay`` (``--feed-delay`` / ``BFP_FEED_DELAY``, in blocks) withholds each
simulated CTI entry until that many blocks after the ransom was paid, as real
feeds lag real incidents. With a delay the rules lose taint / exposure for the
length of the campaign, which is exactly when the trained, behaviour-only model
earns its place.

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
from .graph import FEATURES, NEIGHBOUR_FEATURES, NO_TAINT, LiveAddressGraph, canon
from .learned import DEFAULT_MODEL_PATH, LearnedChainDetector
from .rpc import BitcoinRPC, RPCError

__all__ = ["LiveMonitor", "main"]

NON_ILLICIT_ROLES = {"exchange_deposit_receiving_illicit"}
MAX_SNAPSHOTS = 60000     # (address, block) training rows kept in memory / exported


class LiveMonitor:
    def __init__(self, rpc: BitcoinRPC, live_dir: str | None = None, window_blocks: int = 6,
                 threshold: float = 0.5, warmup_addresses: int = 40, poll_s: float = 1.0,
                 max_reports: int = 40, explorer_url: str = "",
                 model_path: str | None = DEFAULT_MODEL_PATH, feed_delay: int = 0,
                 log=print) -> None:
        self.rpc = rpc
        self.live_dir = live_dir
        self.window_blocks = window_blocks
        self.threshold = threshold
        self.warmup_addresses = warmup_addresses
        self.poll_s = poll_s
        self.max_reports = max_reports
        self.explorer_url = explorer_url.rstrip("/")
        self.model_path = model_path
        self.feed_delay = max(0, int(feed_delay))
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
        self.model = self._load_model()
        self.alerts: dict[int, dict] = {}
        self.timeline: list[dict] = []
        self.feed_entries: list[dict] = []
        self._feed_all: list[dict] = []          # every entry in the file, visible or not yet
        self._feed_sig = None
        self.snapshots: list[tuple] = []         # (height, node id, own features, sender context)
        self.started = datetime.now(timezone.utc).isoformat(timespec="seconds")

    def _path(self, *p: str) -> str:
        return live_path(*p, root=self.live_dir)

    def _load_model(self) -> LearnedChainDetector | None:
        """The trained detector, if ``scripts/train_chain_detector.py`` has written one."""
        if not self.model_path or not os.path.exists(self.model_path):
            return None
        try:
            model = LearnedChainDetector.load(self.model_path, graph=self.graph)
        except Exception as exc:  # noqa: BLE001 - a bad checkpoint must not stop the monitor
            self.log(f"[monitor] trained model at {self.model_path} not usable: {exc}")
            return None
        self.log(f"[monitor] trained model loaded: {model.model_id}, threshold "
                 f"{model.threshold:.3f}, trained on {model.meta.get('train_rows', '?')} rows")
        return model

    # ------------------------------------------------------------------ #
    # feed
    # ------------------------------------------------------------------ #
    def _load_feed(self) -> bool:
        """Re-read the feed file when it changed; apply the feed delay. True if the
        set of *visible* listed addresses changed (taint was recomputed)."""
        path = self._path("demo_feed.json")
        try:
            sig = os.path.getmtime(path)
        except OSError:
            sig = None
        if sig != self._feed_sig:
            self._feed_sig = sig
            data = read_json(path, {}) or {}
            self._feed_all = [e for e in data.get("entries", []) if e.get("address")]
        h = self.graph.height
        visible = [e for e in self._feed_all
                   if int(e.get("listed_at_height") or 0) + self.feed_delay <= h
                   or not self.feed_delay]
        if [e["address"] for e in visible] == [e["address"] for e in self.feed_entries]:
            return False
        self.feed_entries = visible
        self.graph.set_listed({e["address"]: e.get("feed", "ransomwhere") for e in visible})
        waiting = len(self._feed_all) - len(visible)
        self.log(f"[monitor] CTI feed: {len(visible)} listed address(es)"
                 + (f", {waiting} not published yet (feed delay {self.feed_delay} blocks)"
                    if waiting else ""))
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
        new_alerts = len(self._pending_alerts)
        new_alerts += self._score_with_model(sorted(scores), h)
        self._snapshot(sorted(touched), h)
        ms = (time.perf_counter() - t0) * 1000
        n_tx = len(block.get("tx", []))
        self.timeline.append({"height": h, "txs": n_tx, "touched": len(touched),
                              "scored": len(scores), "new_alerts": new_alerts,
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

    def _score_with_model(self, ids: list[int], h: int) -> int:
        """Score the window's addresses with the trained model; alert on its threshold.
        Returns how many addresses it alerted that had no alert before."""
        if self.model is None or not ids:
            return 0
        new = 0
        for nid, s in zip(ids, self.model.score(ids)):
            s = float(s)
            a = self.alerts.get(nid)
            if s >= self.model.threshold:
                new += int(a is None)
                self._raise_alert(nid, s, h, source="model")
            elif a is not None:
                a["model_score"] = round(s, 4)
        return new

    def _snapshot(self, ids: list[int], h: int) -> None:
        """Remember the features of the addresses this block touched, as scored now."""
        if not ids:
            return
        own = self.graph.features(ids)
        nbr = self.graph.neighbour_features(ids)
        self.snapshots.extend((h, nid, own[k], nbr[k]) for k, nid in enumerate(ids))
        if len(self.snapshots) > MAX_SNAPSHOTS:
            del self.snapshots[: len(self.snapshots) - MAX_SNAPSHOTS]

    def _raise_alert(self, nid: int, score: float, h: int, source: str = "rules") -> None:
        """Record that ``source`` ("rules" or "model") flagged ``nid`` at block ``h``."""
        a = self.alerts.get(nid)
        if a is None:
            first_seen = self.graph.first_height(nid)
            a = self.alerts[nid] = {"node_id": nid, "address": self.graph.addresses[nid],
                                    "first_alert_height": h, "first_seen_height": first_seen,
                                    "max_score": 0.0, "detected_by": []}
            self.log(f"[monitor] ALERT h{h} {a['address'][:20]}... score {score:.3f} ({source})")
        if source not in a["detected_by"]:
            a["detected_by"] = sorted([*a["detected_by"], source])
            a[f"first_{source}_alert_height"] = h
        if source == "model":
            a["model_score"] = round(float(score), 4)
            a["max_model_score"] = round(max(a.get("max_model_score", 0.0), float(score)), 4)
        else:
            a["score"] = round(float(score), 4)
        a.setdefault("score", round(float(score), 4))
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
            model_expl = self.model.explain(nid) if self.model is not None else []
            by = a.get("detected_by") or ["rules"]
            report = reporter.render(nid, attribution, None, flow)
            narrative = report.narrative.replace(
                "Explanation unavailable (not computed yet - explanations run offline).",
                "Live explanations below: rule contributions, and the trained model's features.")
            narrative += ("\n## Detected by\n"
                          + ", ".join({"rules": "rules + anomaly detector",
                                       "model": "trained model (behaviour only)"}[b] for b in by)
                          + "\n")
            narrative += "\n## Live explanation (logit contributions)\n" + ("\n".join(
                f"- {e['rule']}: +{e['contribution']:.2f} - {e['why']}" for e in expl)
                or "- no rule matched") + "\n"
            if model_expl:
                narrative += ("\n## Trained model (score "
                              f"{a.get('max_model_score', a.get('model_score', 0.0)):.3f}, threshold "
                              f"{self.model.threshold:.3f})\n" + "\n".join(
                                  f"- {e['label']} = {e['value']:g}: {e['contribution']:+.3f}"
                                  for e in model_expl) + "\n")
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
                "model_explanation": model_expl,
                "rule_score": round(float(self.detector.score([nid])[0]), 4),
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

    def _detector_metrics(self, source: str | None, illicit: set[str], roles: dict[str, str]) -> dict:
        """Precision / recall / delay of one detector's alerts (``None`` = either one)."""
        key = "first_alert_height" if source is None else f"first_{source}_alert_height"
        mine = [a for a in self.alerts.values() if source is None or source in a["detected_by"]]
        flagged = {a["address"] for a in mine}
        tp = len(illicit & flagged)
        fp = len(flagged - set(roles))
        fn = len(illicit - flagged)
        delays = [a[key] - a["first_seen_height"] for a in mine if a["address"] in illicit]
        return {"flagged": len(flagged), "true_positives": tp, "false_positives": fp,
                "missed": fn,
                "precision": round(tp / (tp + fp), 3) if tp + fp else None,
                "recall": round(tp / (tp + fn), 3) if tp + fn else None,
                "mean_blocks_to_detect": round(float(np.mean(delays)), 2) if delays else None}

    def _metrics(self, roles: dict[str, str]) -> dict:
        illicit = {a for a, r in roles.items() if r not in NON_ILLICIT_ROLES and a in self.graph.id_of}
        flagged = {a["address"] for a in self.alerts.values()}
        out = {"illicit_addresses_on_chain": len(illicit),
               **self._detector_metrics(None, illicit, roles),
               "missed_roles": sorted({roles[a] for a in illicit - flagged}),
               "by_role": self._by_role(roles)}
        # each detector on its own, so the dashboard can compare rules with the trained model
        out["by_detector"] = {"rules": self._detector_metrics("rules", illicit, roles)}
        if self.model is not None:
            out["by_detector"]["model"] = self._detector_metrics("model", illicit, roles)
            out["by_detector"]["either"] = self._detector_metrics(None, illicit, roles)
        return out

    def _by_role(self, roles: dict[str, str]) -> dict:
        """Per laundering stage: how many addresses are on chain and how many were
        flagged, in total and by each detector. Peel hops are pooled
        ("peel_hop_3" -> "peel_hop")."""
        by = {a["address"]: a["detected_by"] for a in self.alerts.values()}
        out: dict[str, dict] = {}
        for a, r in roles.items():
            if a not in self.graph.id_of:
                continue
            key = "peel_hop" if r.startswith("peel_hop") else r
            d = out.setdefault(key, {"total": 0, "flagged": 0, "flagged_rules": 0,
                                     "flagged_model": 0,
                                     "illicit": key not in NON_ILLICIT_ROLES})
            d["total"] += 1
            d["flagged"] += int(a in by)
            d["flagged_rules"] += int("rules" in by.get(a, ()))
            d["flagged_model"] += int("model" in by.get(a, ()))
        if self.model is None:
            for d in out.values():
                d.pop("flagged_model")
                d.pop("flagged_rules")
        return dict(sorted(out.items()))

    def _campaign_of(self) -> dict[str, str]:
        gt = read_json(self._path("ground_truth.json"), {}) or {}
        return {a: c.get("id", "") for c in gt.get("campaigns", []) for a in c.get("roles", {})}

    def _write_dataset(self, roles: dict[str, str]) -> None:
        """Export the run as a labelled dataset: one row per address (with its
        ground-truth role and the monitor's verdict) and one row per payment."""
        g = self.graph
        campaign = self._campaign_of()
        own, nbr = g.features(), g.neighbour_features()
        names = [n for n in FEATURES if n != "taint_hops"] + list(NEIGHBOUR_FEATURES)

        def label(addr: str) -> dict:
            role = roles.get(addr)
            return {"role": role or "normal", "campaign": campaign.get(addr, ""),
                    "illicit": int(role is not None and role not in NON_ILLICIT_ROLES)}

        def feats(o, b) -> dict:
            vals = [float(v) for n, v in zip(FEATURES, o) if n != "taint_hops"] + list(map(float, b))
            return {n: round(v, 6) for n, v in zip(names, vals)}

        rows = []
        for nid in range(g.num_nodes):
            addr = g.addresses[nid]
            al = self.alerts.get(nid)
            rows.append({
                "address": addr, "first_seen_height": g.first_height(nid),
                "n_tx": len(g.txids(nid)), **label(addr),
                "cti_listed": int(addr in g.listed),
                "taint_hops": "" if g.taint_hops(nid) == NO_TAINT else g.taint_hops(nid),
                "flagged": int(al is not None),
                "detected_by": "+".join(al["detected_by"]) if al else "",
                "max_score": al["max_score"] if al else "",
                "first_alert_height": al["first_alert_height"] if al else "",
                **feats(own[nid], nbr[nid])})
        _write_csv(self._path("dataset_addresses.csv"), rows)
        # one row per (address, block): the features as they were when that block was
        # scored. This is what scripts/train_chain_detector.py trains on.
        _write_csv(self._path("dataset_snapshots.csv"), [
            {"height": h, "address": g.addresses[nid], **label(g.addresses[nid]),
             "taint_hops": "" if int(o[FEATURES.index("taint_hops")]) == NO_TAINT
             else int(o[FEATURES.index("taint_hops")]), **feats(o, b)}
            for h, nid, o, b in self.snapshots])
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
            "model": None if self.model is None else {
                "id": self.model.model_id, "threshold": round(self.model.threshold, 4),
                **{k: self.model.meta.get(k) for k in (
                    "trained", "train_rows", "train_addresses", "train_campaigns",
                    "test_campaigns", "test_auprc", "test_precision", "test_recall",
                    "training_seed", "source")}},
            "feed_delay_blocks": self.feed_delay,
            "feed_entries_waiting": len(self._feed_all) - len(self.feed_entries),
            "snapshots": len(self.snapshots),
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
    ap.add_argument("--model", default=os.environ.get("BFP_CHAIN_MODEL", DEFAULT_MODEL_PATH),
                    help="trained detector checkpoint ('' = rules only)")
    ap.add_argument("--feed-delay", type=int, default=int(os.environ.get("BFP_FEED_DELAY") or 0),
                    help="blocks between a ransom payment and its CTI feed entry becoming "
                         "visible to the monitor (0 = listed at once)")
    args = ap.parse_args(argv)
    LiveMonitor(BitcoinRPC(), window_blocks=args.window, threshold=args.threshold,
                poll_s=args.poll, explorer_url=args.explorer_url,
                model_path=args.model or None, feed_delay=args.feed_delay).run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
