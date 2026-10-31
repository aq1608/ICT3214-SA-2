"""One-command reproducible demo entry point.

Usage:
    python scripts/demo.py --config configs/default.yaml
    # or, after install:  bfp-demo --config configs/default.yaml

Regenerates artifacts from a fixed seed and runs the end-to-end pipeline.
See Requirements 12.3, 12.4.
"""
from __future__ import annotations

import argparse


def main() -> int:
    parser = argparse.ArgumentParser(description="bfp reproducible demo")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--raw-dir", default="artifacts/raw")
    parser.add_argument("--seed", type=int, default=42)
    _args = parser.parse_args()

    # TODO integration: build graph -> train/select detector -> attribute ->
    # explain -> report, assert byte-identical artifacts, exit non-zero on
    # failure/divergence.
    raise NotImplementedError("scripts/demo.py - integration")


if __name__ == "__main__":
    raise SystemExit(main())
