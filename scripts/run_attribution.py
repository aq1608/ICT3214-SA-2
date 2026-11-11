"""Attribution run on the Elliptic++ wallet graph (Member 5).

Matches flagged wallets against the CTI feeds, clusters them into actors,
maps ATT&CK techniques, exports STIX 2.1 bundles and writes the attribution
coverage numbers for the evaluation.

    python scripts/run_attribution.py                      # labels stand in for the detector
    python scripts/run_attribution.py --scores scores.npy  # P(illicit) per wallet node
    python scripts/run_attribution.py --reports 20         # + forensic reports (needs --scores)

Inputs (Member 1, see docs/DATA.md section 9): artifacts/wallets/graph,
artifacts/wallets/address_index.parquet, artifacts/feed_addresses.parquet.
Outputs: artifacts/reports/attribution/{coverage.json,coverage.md,clusters.json,stix/},
and with --reports, artifacts/reports/forensic/.

Without --scores, "flagged" = wallets labelled illicit in Elliptic++. That is a
stand-in until the winning detector lands, and every output says so.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict, replace

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bfp.attribute import (  # noqa: E402
    ActorClustererImpl,
    AttackMapperImpl,
    FeedMatcherImpl,
    StixExporterImpl,
    attribution_for,
    coverage_report,
    load_feed_context,
)
from bfp.data import io as dio  # noqa: E402  (scripts may use bfp.data; packages may not)
from bfp.data.address import AddressCanonicalizerImpl, load_address_index  # noqa: E402
from bfp.explain import ForensicReporterImpl, FundFlowTracerImpl, save_report  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--artifacts", default="artifacts")
    ap.add_argument("--scores", help=".npy of P(illicit) per wallet node (detector output)")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--max-unattributed-stix", type=int, default=20,
                    help="STIX bundles for the N largest unattributed clusters (all attributed ones)")
    ap.add_argument("--reports", type=int, default=0, help="forensic reports for N flagged wallets")
    ap.add_argument("--max-hops", type=int, default=5)
    ap.add_argument("--timestamp", default="2024-01-01T00:00:00.000Z",
                    help="fixed STIX timestamp so reruns are byte-identical")
    args = ap.parse_args()

    root = args.artifacts
    out = os.path.join(root, "reports", "attribution")
    os.makedirs(os.path.join(out, "stix"), exist_ok=True)

    graph = dio.load_graph(os.path.join(root, "wallets", "graph"))
    index = load_address_index(os.path.join(root, "wallets", "address_index.parquet"))
    context = load_feed_context(os.path.join(root, "feed_addresses.parquet"))
    addr = np.asarray(index.canonical_address, dtype=object)

    if args.scores:
        scores = np.load(args.scores)
        if scores.shape != (graph.num_nodes,):
            raise SystemExit(f"--scores must have shape ({graph.num_nodes},), got {scores.shape}")
        flagged_nodes = np.flatnonzero(scores >= args.threshold)
        source = f"detector scores {args.scores} at threshold {args.threshold}"
    else:
        scores = None
        flagged_nodes = np.flatnonzero(graph.labels == 1)
        source = "STAND-IN: Elliptic++ illicit labels (no detector scores given)"
    flagged = addr[flagged_nodes].tolist()
    print(f"flagged wallets: {len(flagged):,} ({source})")

    feed_listed = addr[np.array([k is not None for k in index.feed_key])].tolist()
    matcher = FeedMatcherImpl(canonicalize=AddressCanonicalizerImpl(strict=True).try_canonicalize)
    hits = matcher.match(sorted(set(flagged) | set(feed_listed)), index)

    clusterer = ActorClustererImpl(flagged=flagged, index=index, context=context)
    clusters = clusterer.cluster(hits, graph)
    mapper = AttackMapperImpl(context)
    clusters = [replace(c, attack_techniques=mapper.map_techniques(c)) for c in clusters]

    exporter = StixExporterImpl(args.timestamp)
    attributed = [c for c in clusters if c.label is not None]
    unattributed = sorted((c for c in clusters if c.label is None), key=lambda c: -len(c.wallets))
    for c in attributed + unattributed[: args.max_unattributed_stix]:
        with open(os.path.join(out, "stix", f"{c.actor_id}.json"), "w", encoding="utf-8") as f:
            json.dump(exporter.export(c, c.wallets), f, indent=2, sort_keys=True)

    flagged_set = set(flagged)
    feed_label = {h.feed_key: graph.labels[int(np.flatnonzero(addr == h.feed_key)[0])] for h in hits}
    cov = dict(coverage_report(flagged, hits, clusters, feed_wallets_in_graph=len(feed_listed)))
    cov.update({
        "flag_source": source,
        "matcher": matcher.last_report,
        "clusterer": clusterer.last_report,
        "feed_wallet_labels": {"illicit": int(sum(v == 1 for v in feed_label.values())),
                               "licit": int(sum(v == 0 for v in feed_label.values())),
                               "unknown": int(sum(v == -1 for v in feed_label.values()))},
        "unattributed_cluster_sizes": {
            "max": max((len(c.wallets) for c in unattributed), default=0),
            "singletons": sum(len(c.wallets) == 1 for c in unattributed)},
    })
    with open(os.path.join(out, "coverage.json"), "w", encoding="utf-8") as f:
        json.dump(cov, f, indent=2, sort_keys=True, default=int)
    with open(os.path.join(out, "clusters.json"), "w", encoding="utf-8") as f:
        json.dump([asdict(c) for c in attributed] +
                  [asdict(c) for c in unattributed[: args.max_unattributed_stix]],
                  f, indent=2, sort_keys=True)

    md = ["# Attribution coverage (Elliptic++ wallets)", "", f"Flagged wallets: {source}.", "",
          "| Metric | Value |", "|---|---|"]
    for k in ("flagged_wallets", "flagged_with_feed_hit", "coverage", "feed_wallets_in_graph",
              "feed_wallets_flagged", "clusters", "attributed_clusters", "unattributed_clusters",
              "with_attack_technique"):
        v = cov[k]
        md.append(f"| {k} | {v:.4%} |" if k == "coverage" else f"| {k} | {v:,} |")
    md += ["", f"Feed-listed wallets by Elliptic++ label: {cov['feed_wallet_labels']}", "",
           "| Actor | Wallets | Flagged | ATT&CK |", "|---|---|---|---|"]
    for c in attributed:
        md.append(f"| {c.label} | {len(c.wallets)} | {len(flagged_set & set(c.wallets))} | "
                  f"{', '.join(c.attack_techniques) or '-'} |")
    with open(os.path.join(out, "coverage.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))

    if args.reports:
        if scores is None:
            print("\n--reports needs --scores: a verdict needs a real risk score, not a label.")
        else:
            listed_nodes = [int(np.flatnonzero(addr == h.feed_key)[0]) for h in hits]
            tracer = FundFlowTracerImpl(targets=listed_nodes)
            reporter = ForensicReporterImpl(risk_scores={int(n): float(scores[n]) for n in flagged_nodes},
                                            threshold=args.threshold, stix_exporter=exporter,
                                            node_labels={int(n): addr[n] for n in flagged_nodes})
            # attributed first, then the rest, so reports show both outcomes
            order = sorted(flagged_nodes.tolist(), key=lambda n: addr[n] not in feed_label)
            for n in order[: args.reports]:
                rep = reporter.render(n, attribution_for([addr[n]], clusters), None,
                                      tracer.trace(graph, n, args.max_hops))
                save_report(rep, os.path.join(root, "reports", "forensic"))
            print(f"\nwrote {min(args.reports, len(order))} forensic report(s) to "
                  f"{os.path.join(root, 'reports', 'forensic')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
