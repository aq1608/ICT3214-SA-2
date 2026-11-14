"""Forensic report generation (Member 5).

Render verdict (ILLICIT if risk >= threshold else LICIT), attribution (actor or
explicit unattributed), ATT&CK tags, STIX reference, traced fund-flow path, and
fidelity/sparsity. Unavailable sections get an explicit indication; the rest
still render. See design Algorithm 8 and Requirements 9.5-9.7.

The risk score comes from ``risk_scores`` (precomputed, e.g. by the streaming
scorer) or from ``detector.score([node_id])``; a report without a risk score
would have no verdict, so that is the one hard requirement. The STIX bundle is
built by ``stix_exporter`` (any object with ``export(actor, wallets)``) - the
attribute package is injected, not imported, to keep packages decoupled.
``explanation`` may be ``None`` while it is still queued offline.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import asdict, replace
from typing import Any, Mapping

from bfp.contracts import (
    Attribution,
    DetectorInference,
    Explanation,
    ForensicReport,
    Path,
)

ILLICIT, LICIT = "ILLICIT", "LICIT"
UNAVAILABLE = "unavailable"


class ForensicReporterImpl:
    """Render an investigator-ready forensic report.

    Args:
        detector: winning detector; gives the risk score and default threshold.
        risk_scores: precomputed ``{node_id: P(illicit)}``; takes precedence.
        threshold: operating threshold; default ``detector.threshold`` else 0.5.
        stix_exporter: object with ``export(actor, wallets) -> dict``.
        node_labels: optional ``{node_id: display name}`` (e.g. txId / address).
        max_paths_in_narrative: paths spelled out in the narrative.
    """

    def __init__(
        self,
        detector: DetectorInference | None = None,
        risk_scores: Mapping[int, float] | None = None,
        threshold: float | None = None,
        stix_exporter: Any | None = None,
        node_labels: Mapping[int, str] | None = None,
        max_paths_in_narrative: int = 5,
    ) -> None:
        self.detector = detector
        self.risk_scores = risk_scores
        if threshold is None:
            threshold = float(detector.threshold) if detector is not None else 0.5
        self.threshold = float(threshold)
        self.stix_exporter = stix_exporter
        self.node_labels = node_labels or {}
        self.max_paths_in_narrative = max_paths_in_narrative

    def _risk(self, node_id: int) -> float:
        if self.risk_scores is not None and node_id in self.risk_scores:
            risk = float(self.risk_scores[node_id])
        elif self.detector is not None:
            risk = float(self.detector.score([node_id])[0])
        else:
            raise ValueError(f"no risk score for node {node_id}: give a detector or risk_scores")
        if not (math.isfinite(risk) and 0.0 <= risk <= 1.0):
            raise ValueError(f"risk score for node {node_id} must be in [0, 1], got {risk}")
        return risk

    def _name(self, node_id: int) -> str:
        label = self.node_labels.get(node_id)
        return f"{node_id} ({label})" if label else str(node_id)

    def _stix(self, attribution: Attribution) -> tuple[dict, str]:
        actor = attribution.actor
        wallets = list(attribution.wallets) or (list(actor.wallets) if actor else [])
        if actor is None or not wallets:
            return {}, f"{UNAVAILABLE} - no wallet-level attribution for this node"
        if self.stix_exporter is None:
            return {}, f"{UNAVAILABLE} - no STIX exporter configured"
        techniques = list(attribution.attack_techniques) or list(actor.attack_techniques)
        try:
            bundle = self.stix_exporter.export(replace(actor, attack_techniques=techniques), wallets)
        except Exception as exc:  # noqa: BLE001 - an invalid bundle is reported, never kept
            return {}, f"{UNAVAILABLE} - export failed: {type(exc).__name__}: {exc}"
        return bundle, bundle["id"]

    def render(
        self,
        node_id: int,
        attribution: Attribution,
        explanation: Explanation | None,
        flow: list[Path],
    ) -> ForensicReport:
        node_id = int(node_id)
        risk = self._risk(node_id)
        verdict = ILLICIT if risk >= self.threshold else LICIT
        bundle, stix_ref = self._stix(attribution)

        lines = [f"# Forensic report - node {self._name(node_id)}", "",
                 f"**Verdict: {verdict}** (risk {risk:.4f}, threshold {self.threshold:.4f})", ""]

        lines.append("## Attribution")
        if attribution.label is not None:
            lines.append(f"Actor: **{attribution.label}** "
                         f"(cluster `{attribution.actor.actor_id if attribution.actor else '-'}`), "
                         "named by CTI feed evidence.")
        elif attribution.actor is not None:
            lines.append(f"Unattributed: no CTI feed lists any wallet of this node. On-chain cluster "
                         f"`{attribution.actor.actor_id}` ({len(attribution.actor.wallets)} wallet(s)); "
                         "no actor is claimed.")
        else:
            lines.append("Unattributed: no wallet of this node was matched or clustered.")
        if attribution.wallets:
            shown = ", ".join(f"`{w}`" for w in attribution.wallets[:10])
            more = f" (+{len(attribution.wallets) - 10} more)" if len(attribution.wallets) > 10 else ""
            lines.append(f"Wallets: {shown}{more}")
        lines.append("")

        lines.append("## MITRE ATT&CK")
        techniques = list(attribution.attack_techniques) or (
            list(attribution.actor.attack_techniques) if attribution.actor else [])
        lines.append(", ".join(techniques) if techniques else
                     "No technique mapped: no ATT&CK criterion was met by the evidence.")
        lines.append("")

        lines.append("## STIX 2.1")
        lines.append(f"Bundle: `{stix_ref}`" if bundle else f"Bundle: {stix_ref}")
        lines.append("")

        lines.append("## Fund flow")
        if flow:
            lines.append(f"{len(flow)} path(s) to known-illicit / listed nodes; shortest first:")
            for p in flow[: self.max_paths_in_narrative]:
                lines.append("- " + " -> ".join(self._name(n) for n in p.nodes)
                             + f" ({len(p.nodes) - 1} hop(s))")
        else:
            lines.append("No path: no known-illicit or listed node is reachable within the hop limit.")
        lines.append("")

        lines.append("## Explanation")
        if explanation is None:
            subgraph, fidelity, sparsity = [], float("nan"), float("nan")
            lines.append(f"Explanation {UNAVAILABLE} (not computed yet - explanations run offline).")
        else:
            subgraph = list(explanation.subgraph)
            fidelity, sparsity = float(explanation.fidelity), float(explanation.sparsity)
            method = "SubgraphX" if explanation.used_primary_explainer else \
                "GNNExplainer baseline (SubgraphX failed or ran out of time)"
            lines.append(f"Method: {method}. Key subgraph: {len(subgraph)} node(s) "
                         f"{subgraph[:15]}{' ...' if len(subgraph) > 15 else ''}")
            lines.append(f"Fidelity {fidelity:.3f} (prediction drop when removed), "
                         f"sparsity {sparsity:.3f}.")

        return ForensicReport(
            node_id=node_id, risk_score=risk, verdict=verdict, attribution=attribution,
            stix_bundle=bundle, fund_flow_paths=list(flow), explanation_subgraph=subgraph,
            fidelity=fidelity, sparsity=sparsity, narrative="\n".join(lines) + "\n")


# --------------------------------------------------------------------------- #
# persistence
# --------------------------------------------------------------------------- #
def _json_safe(o: Any) -> Any:
    if isinstance(o, float) and not math.isfinite(o):
        return None
    if isinstance(o, dict):
        return {k: _json_safe(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_json_safe(v) for v in o]
    return o


def report_to_dict(report: ForensicReport) -> dict:
    """JSON-ready dict (NaN -> null; the STIX bundle is referenced by id)."""
    d = asdict(report)
    d["stix_bundle"] = report.stix_bundle.get("id") if report.stix_bundle else None
    return _json_safe(d)


def save_report(report: ForensicReport, out_dir: str = "artifacts/reports") -> dict[str, str]:
    """Write ``<node>.json``, ``<node>.md`` and (if any) ``<node>.stix.json``."""
    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.join(out_dir, f"node_{report.node_id}")
    paths = {"json": stem + ".json", "md": stem + ".md"}
    with open(paths["json"], "w", encoding="utf-8") as f:
        json.dump(report_to_dict(report), f, indent=2, sort_keys=True)
    with open(paths["md"], "w", encoding="utf-8") as f:
        f.write(report.narrative)
    if report.stix_bundle:
        paths["stix"] = stem + ".stix.json"
        with open(paths["stix"], "w", encoding="utf-8") as f:
            json.dump(report.stix_bundle, f, indent=2, sort_keys=True)
    return paths
