"""End-to-end batch pipeline wiring (owner: you / integration).

Compose data -> detect (winning model) -> attribute -> explain -> report.
Fill in once the member packages land. See design "Example Usage".
"""
from __future__ import annotations

from bfp.contracts import ForensicReport


def run_pipeline(raw_dir: str, config_path: str) -> list[ForensicReport]:
    """Run detect -> attribute -> explain and return forensic reports."""
    raise NotImplementedError("bfp.pipeline.run_pipeline - integration")
