"""Dashboard page render functions (Member 6).

Each page reads PRECOMPUTED artifacts (graph, checkpoints,
artifacts/results/*.json, STIX bundles, forensic reports) and renders Streamlit
UI. None of them train or score live. Fill in each body; keep the names stable
(app.py routes to them by name).
"""
from __future__ import annotations


def overview() -> None:
    """KPIs: counts of flagged / attributed / unattributed, best-model AUPRC.

    Requirements: 12.1
    """
    raise NotImplementedError("bfp.dashboard.pages.overview - Member 6")


def model_comparison() -> None:
    """PR curves for all detectors + table of measured vs published AUPRC and F1.

    Reads artifacts/results/*.json. Requirements: 5.3
    """
    raise NotImplementedError("bfp.dashboard.pages.model_comparison - Member 6")


def live_stream() -> None:
    """Replay time steps with an alert feed and latency/throughput readouts.

    Requirements: 11.6, 11.7
    """
    raise NotImplementedError("bfp.dashboard.pages.live_stream - Member 6")


def entity_investigation() -> None:
    """Selected entity: score -> attribution -> ATT&CK -> STIX -> report.

    Show a missing-stage indication when a stage is absent; still render upstream
    stages. Use at least one non-synthetic real-world example. Requirements: 12.1, 12.2
    """
    raise NotImplementedError("bfp.dashboard.pages.entity_investigation - Member 6")


def fund_flow_view() -> None:
    """Interactive fund-flow path + SubgraphX explanation subgraph.

    Use pyvis or streamlit-agraph over precomputed explanation artifacts.
    Requirements: 9.3, 9.5
    """
    raise NotImplementedError("bfp.dashboard.pages.fund_flow_view - Member 6")


def synthetic_validation() -> None:
    """Real vs synthetic degree/clustering histograms with MMD/Wasserstein values.

    Requirements: 3.5, 3.6
    """
    raise NotImplementedError("bfp.dashboard.pages.synthetic_validation - Member 6")


def downloads() -> None:
    """Per-entity download of the STIX .json bundle and the forensic report.

    Requirements: 8.1, 9.5
    """
    raise NotImplementedError("bfp.dashboard.pages.downloads - Member 6")
