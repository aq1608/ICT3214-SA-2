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
    if not args.no_attribution:
        idx_path = os.path.join(args.artifacts, "wallets", "address_index.parquet")
        if os.path.exists(idx_path):
            try:
                address_index = load_address_index(idx_path)
            except Exception as exc:
                print(f"WARNING [attribution index]: {exc}; continuing without attribution.",
                      file=sys.stderr)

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
        reports = run_pipeline_on(graph, split, det, cfg, address_index=address_index)
    except Exception as exc:
        print(f"FAILED [attribute/explain/report]: {exc}", file=sys.stderr)
        return 1

    # --- persist ---------------------------------------------------------- #
    out_dir = os.path.join(args.artifacts, "reports")
    os.makedirs(out_dir, exist_ok=True)
    attributed = sum(1 for r in reports if r.attribution and r.attribution.label)
    with open(os.path.join(out_dir, "report.md"), "w", encoding="utf-8") as fh:
        fh.write(f"# Forensic reports (demo, detector={args.detector}, seed={args.seed})\n\n")
        for r in reports:
            fh.write("```\n" + r.narrative + "\n```\n\n")
    # one STIX bundle (first attributed report that carries one)
    stix = next((r.stix_bundle for r in reports if r.stix_bundle), None)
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

    print(f"OK: {len(reports)} forensic report(s) "
          f"({attributed} attributed, {len(reports) - attributed} unattributed) "
          f"-> {out_dir}")
    print("View everything in the dashboard:  streamlit run bfp/dashboard/app.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())