"""Forensic report generation (Member 5).

Render verdict (ILLICIT if risk >= threshold else LICIT), attribution (actor or
explicit unattributed), ATT&CK tags, STIX reference, traced fund-flow path, and
fidelity/sparsity. Unavailable sections get an explicit indication; the rest
still render. See design Algorithm 8 and Requirements 9.5-9.7.
"""
from __future__ import annotations

from bfp.contracts import Attribution, Explanation, ForensicReport, Path


class ForensicReporterImpl:
    """Render an investigator-ready forensic report."""

    def render(
        self,
        node_id: int,
        attribution: Attribution,
        explanation: Explanation,
        flow: list[Path],
    ) -> ForensicReport:
        raise NotImplementedError("bfp.explain.report - Member 5")
