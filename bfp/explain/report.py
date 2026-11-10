"""Forensic report generation.

Renders an investigator-ready `ForensicReport` for a flagged node (design
Algorithm 8, Requirements 9.5-9.7):

* verdict = ILLICIT if risk_score >= threshold else LICIT (9.7);
* attribution section: the actor label, or an explicit "UNATTRIBUTED" line when
  none (never a fabricated actor);
* MITRE ATT&CK tags, a STIX bundle reference, a traced fund-flow path, and the
  SubgraphX fidelity / sparsity;
* any section whose input is missing renders an explicit "(unavailable)" line
  while every other section still renders (9.6).

`render` keeps the protocol signature (node_id, attribution, explanation, flow)
and adds optional ``risk_score``, ``threshold`` and ``stix_bundle`` so a full
report can be produced; defaults keep it callable with the base four arguments.
"""
from __future__ import annotations

from bfp.contracts import Attribution, Explanation, ForensicReport, Path

__all__ = ["ForensicReporterImpl"]


class ForensicReporterImpl:
    """Render an investigator-ready forensic report."""

    def render(
        self,
        node_id: int,
        attribution: Attribution,
        explanation: Explanation,
        flow: list[Path],
        risk_score: float = 0.0,
        threshold: float = 0.5,
        stix_bundle: dict | None = None,
    ) -> ForensicReport:
        verdict = "ILLICIT" if risk_score >= threshold else "LICIT"

        # attribution section (honest: explicit unattributed when no actor)
        if attribution is not None and attribution.label:
            actor_line = f"Actor: {attribution.label}"
        else:
            actor_line = "Actor: UNATTRIBUTED (no feed match; clustered by behaviour)"

        techniques = list(attribution.attack_techniques) if attribution else []
        attack_line = ("ATT&CK: " + ", ".join(techniques)) if techniques \
            else "ATT&CK: (none mapped)"

        stix_line = (f"STIX: bundle {stix_bundle.get('id')}" if stix_bundle
                     else "STIX: (unavailable)")

        if flow:
            path_line = "Fund-flow: " + " ; ".join(
                " -> ".join(str(n) for n in p.nodes) for p in flow[:5])
        else:
            path_line = "Fund-flow: (no path found)"

        if explanation is not None:
            why_line = (f"Why flagged: subgraph {explanation.subgraph} "
                        f"(fidelity={explanation.fidelity:.3f}, "
                        f"sparsity={explanation.sparsity:.3f}"
                        f"{'' if explanation.used_primary_explainer else ', baseline explainer'})")
            fidelity = explanation.fidelity
            sparsity = explanation.sparsity
            subgraph = explanation.subgraph
        else:
            why_line = "Why flagged: (explanation unavailable)"
            fidelity = 0.0
            sparsity = 0.0
            subgraph = []

        narrative = "\n".join([
            f"Forensic report for node {node_id}",
            f"Verdict: {verdict} (risk={risk_score:.3f}, threshold={threshold:.2f})",
            actor_line,
            attack_line,
            stix_line,
            path_line,
            why_line,
        ])

        return ForensicReport(
            node_id=int(node_id),
            risk_score=float(risk_score),
            verdict=verdict,
            attribution=attribution,
            stix_bundle=stix_bundle or {},
            fund_flow_paths=list(flow),
            explanation_subgraph=subgraph,
            fidelity=float(fidelity),
            sparsity=float(sparsity),
            narrative=narrative,
        )