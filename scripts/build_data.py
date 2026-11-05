"""Member 1 - ONE command to rebuild the graph, splits and address index from raw files.

    python scripts/build_data.py                                   # uses configs/default.yaml
    python scripts/build_data.py --dataset elliptic++wallets --out artifacts/wallets
    python scripts/build_data.py --raw data/mock/elliptic --feeds data/mock/feeds   # mock data
    python scripts/build_data.py --verify                          # rebuild + compare fingerprints

Writes (under --out, default ``artifacts``):
    graph/                 processed graph (see bfp/data/io.py for the exact layout)
    splits/                train/val/test node ids + split.json (rule, seed, counts)
    address_index.parquet  canonical_address <-> node_id <-> feed_key
    data_report.json/.md   dataset statistics, class imbalance, per-split + per-time-step tables,
                           feed alignment coverage
Exit code is non-zero on any SchemaError / LeakageError or on --verify divergence.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bfp.data import io as dio  # noqa: E402
from bfp.data.address import AddressCanonicalizerImpl  # noqa: E402
from bfp.data.builder import BuildConfig, GraphBuilderImpl  # noqa: E402
from bfp.data.feeds import load_feeds  # noqa: E402
from bfp.data.split import (  # noqa: E402
    SplitRule,
    SubgraphSplitRule,
    SubgraphSplitterImpl,
    TemporalSplitterImpl,
)


def run(cfg: dict, raw: str, dataset: str, out: str, feeds_dir: str | None) -> dict:
    seed = int(cfg.get("seed", 42))
    sp = cfg["split"]
    dcfg = cfg.get("data", {})
    graph_dir, split_dir = os.path.join(out, "graph"), os.path.join(out, "splits")

    # 1. graph -------------------------------------------------------------------
    builder = GraphBuilderImpl()
    graph = builder.build(raw, BuildConfig(
        seed=seed, dataset=dataset, feature_set=dcfg.get("feature_set", "all"),
        normalize=dcfg.get("normalize", "auto"),
        fit_until_t=None if dataset == "elliptic2" else int(sp["t_train_end"]),
        out_dir=graph_dir))
    res = builder.last_build
    print(f"[graph] {dataset}: {graph.num_nodes:,} nodes, {graph.num_edges:,} edges, "
          f"{graph.node_features.shape[1]} features -> {graph_dir}")

    # 2. splits ------------------------------------------------------------------
    if dataset == "elliptic2":
        splitter = SubgraphSplitterImpl()
        split = splitter.split(graph, SubgraphSplitRule(
            float(sp.get("elliptic2_train_frac", 0.8)), float(sp.get("elliptic2_val_frac", 0.1)),
            seed), res.side_tables["subgraph_membership"])
        for k, v in splitter.subgraph_split.items():
            os.makedirs(split_dir, exist_ok=True)
            # ccIds may be strings; plain text arrays load without pickle
            np.save(os.path.join(split_dir, f"{k}_subgraphs.npy"),
                    v.astype(str) if v.dtype == object else v)
    else:
        splitter = TemporalSplitterImpl()
        split = splitter.split(graph, SplitRule(int(sp["t_train_end"]), int(sp["t_val_end"]), seed))
    dio.save_split(split, split_dir, report=splitter.last_report)
    print(f"[split] {split.split_rule}\n        train={len(split.train_nodes):,} "
          f"val={len(split.val_nodes):,} test={len(split.test_nodes):,} -> {split_dir}")

    # 3. address index -----------------------------------------------------------
    feeds, feed_meta = load_feeds(feeds_dir) if feeds_dir else ({}, pd.DataFrame())
    strict = bool(cfg.get("address", {}).get("strict_address_format", False))
    canon = AddressCanonicalizerImpl(strict=strict, node_keys=res.node_keys,
                                     out_path=os.path.join(out, "address_index.parquet"))
    index = canon.build_index(graph, feeds)
    align = canon.last_report
    # transaction graphs: feed wallets resolve to tx nodes through the Elliptic++ wallet<->tx map
    if "wallet_tx_map" in res.side_tables and feeds:
        w = res.side_tables["wallet_tx_map"]
        w_canon = w["address"].map(lambda a: canon.try_canonicalize(a))
        fcanon = AddressCanonicalizerImpl(strict=True, out_path=None)  # feeds: checksum-valid only
        align["via_wallet_tx_map"] = {}
        for name, addrs in feeds.items():
            fc = {c for c in (fcanon.try_canonicalize(a) for a in addrs) if c is not None}
            hit = w[w_canon.isin(fc)]
            align["via_wallet_tx_map"][name] = {
                "feed_addresses_seen_in_graph": int(hit["address"].nunique()),
                "tx_nodes_touched": int(hit["node_id"].nunique()),
            }
        resolved = w.assign(canonical_address=w_canon)[w_canon.notna()]
        resolved.to_parquet(os.path.join(out, "wallet_tx_index.parquet"), index=False)
    if not feed_meta.empty:
        feed_meta.to_parquet(os.path.join(out, "feed_addresses.parquet"), index=False)
    print(f"[index] {len(index.node_id):,} rows, strict={strict}, "
          f"nodes with feed hit={align['nodes_with_feed_hit']} -> {canon.out_path}")

    # 4. report ------------------------------------------------------------------
    report = {"dataset": dataset, "fingerprint": dio.graph_fingerprint(graph),
              "graph": {k: v for k, v in res.meta.items() if k != "per_time_step"},
              "per_time_step": res.meta["per_time_step"],
              "split": {"rule": split.split_rule, "seed": split.seed, **splitter.last_report},
              "address_alignment": align}
    dio.write_json(report, os.path.join(out, "data_report.json"))
    with open(os.path.join(out, "data_report.md"), "w", encoding="utf-8") as f:
        f.write(render_markdown(report))
    print(f"[report] {os.path.join(out, 'data_report.md')}  fingerprint={report['fingerprint'][:16]}")
    return report


def render_markdown(r: dict) -> str:
    g, s = r["graph"], r["split"]
    lc, ci = g["label_counts"], g["class_imbalance"]
    lines = [
        f"# Data report - `{r['dataset']}`", "",
        f"Fingerprint `{r['fingerprint']}` (identical builds have identical fingerprints).", "",
        "| Quantity | Value |", "|---|---|",
        f"| Nodes | {g['num_nodes']:,} |", f"| Edges (directed, deduplicated) | {g['num_edges']:,} |",
        f"| Node features | {g['num_features']} |", f"| Time steps | {g['time_steps'][0]}-{g['time_steps'][1]} |",
        f"| Illicit / licit / unknown | {lc['illicit']:,} / {lc['licit']:,} / {lc['unknown']:,} |",
        f"| Illicit : licit (labelled) | {ci['illicit_to_licit']} |",
        f"| Illicit : all nodes | {ci['illicit_to_all_nodes']} |",
        f"| Suggested `pos_weight` (licit/illicit) | {ci['pos_weight_licit_over_illicit']} |",
        f"| Mean / max degree | {g['degree']['mean']:.2f} / {g['degree']['max']} |",
        f"| Isolated nodes | {g['degree']['isolated_nodes']:,} |", "",
        "## Cleaning", "", "| Step | Count |", "|---|---|",
        *[f"| {k.replace('_', ' ')} | {v:,} |" for k, v in g["cleaning"].items()], "",
        "## Split", "", f"Rule: {s['rule']} (seed {s['seed']})", "",
        "| Split | Nodes | Time steps | Illicit | Licit | Illicit:licit | Synthetic |",
        "|---|---|---|---|---|---|---|",
    ]
    for name in ("train", "val", "test"):
        p = s["splits"][name]
        ts = f"{p['time_steps'][0]}-{p['time_steps'][1]}" if p["time_steps"] else "-"
        lines.append(f"| {name} | {p['num_nodes']:,} | {ts} | {p['illicit']:,} | {p['licit']:,} | "
                     f"{p['illicit_to_licit']} | {p['synthetic']} |")
    lines += ["", f"Labelled edges crossing splits: {s['cross_split_labelled_edges']:,}; "
                  f"edges crossing time steps: {s['edges_crossing_time_steps']:,}.", "",
              "## Address alignment (CTI feeds)", ""]
    a = r["address_alignment"]
    if a.get("feeds"):
        lines += ["| Feed | Entries | Valid unique | Invalid | Graph nodes matched |", "|---|---|---|---|---|"]
        for n, v in a["feeds"].items():
            lines.append(f"| {n} | {v['entries']:,} | {v['valid_unique']:,} | {v['invalid']:,} | "
                         f"{v['matched_nodes']:,} |")
        if a.get("via_wallet_tx_map"):
            lines += ["", "Via the Elliptic++ wallet<->transaction map:", "",
                      "| Feed | Feed wallets seen in graph | Tx nodes touched |", "|---|---|---|"]
            for n, v in a["via_wallet_tx_map"].items():
                lines.append(f"| {n} | {v['feed_addresses_seen_in_graph']:,} | {v['tx_nodes_touched']:,} |")
    else:
        lines.append("No feed files supplied.")
    lines += ["", "## Per time step", "", "| t | illicit | licit | unknown |", "|---|---|---|---|"]
    lines += [f"| {row['time_step']} | {row['illicit']} | {row['licit']} | {row['unknown']} |"
              for row in r["per_time_step"]]
    if g.get("notes"):
        lines += ["", "## Notes", ""] + [f"- {n}" for n in g["notes"]]
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description="Build graph + splits + address index (Member 1)")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--raw", help="raw dataset dir (default: data.raw_dir in config)")
    ap.add_argument("--dataset", help="override data.dataset")
    ap.add_argument("--out", help="output dir (default: data.out_dir in config)")
    ap.add_argument("--feeds", help="feeds dir (default: data.feeds_dir); '' to skip")
    ap.add_argument("--verify", action="store_true",
                    help="build twice into temp dirs and fail if fingerprints/splits differ")
    a = ap.parse_args()
    with open(a.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    d = cfg.get("data", {})
    raw = a.raw or d.get("raw_dir", "data/raw")
    dataset = a.dataset or d.get("dataset", "elliptic")
    out = a.out or d.get("out_dir", "artifacts")
    feeds = d.get("feeds_dir") if a.feeds is None else (a.feeds or None)

    if a.verify:
        tmp = [tempfile.mkdtemp(prefix="bfp_verify_") for _ in range(2)]
        try:
            reps = [run(cfg, raw, dataset, t, feeds) for t in tmp]
            splits = []
            for t in tmp:
                with open(os.path.join(t, "splits", "split.json"), encoding="utf-8") as f:
                    splits.append(json.load(f)["sha256"])
            idx = [pd.read_parquet(os.path.join(t, "address_index.parquet")) for t in tmp]
            ok = (reps[0]["fingerprint"] == reps[1]["fingerprint"] and splits[0] == splits[1]
                  and idx[0].equals(idx[1]))
            print("[verify]", "IDENTICAL" if ok else "DIVERGED")
            return 0 if ok else 1
        finally:
            for t in tmp:
                shutil.rmtree(t, ignore_errors=True)
    run(cfg, raw, dataset, out, feeds)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
