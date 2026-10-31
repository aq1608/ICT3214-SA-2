"""Download raw datasets and CTI feeds into data/raw/ (owner: integrator).

Datasets: Elliptic / Elliptic++ (Kaggle API). Feeds: Ransomwhere / OFAC /
CryptoScamDB (HTTP). Verify each download against a recorded checksum and never
commit raw data (see .gitignore). Read any API keys from config/env only.
See Requirements 12.5, 12.6.
"""
from __future__ import annotations

import argparse


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch raw datasets and CTI feeds")
    parser.add_argument("--dest", default="data/raw")
    parser.add_argument("--skip-feeds", action="store_true")
    _args = parser.parse_args()

    # TODO integration: Kaggle download for Elliptic/Elliptic++; HTTP download
    # for Ransomwhere/OFAC/CryptoScamDB; verify checksums; write into --dest.
    raise NotImplementedError("scripts/fetch_data.py - integrator")


if __name__ == "__main__":
    raise SystemExit(main())
