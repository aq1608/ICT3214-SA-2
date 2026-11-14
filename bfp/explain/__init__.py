"""Member 5 - Explainability & forensic reporting.

Wrap the winning detector with SubgraphX (primary) + GNNExplainer (baseline),
trace fund-flow paths, and render forensic reports. Explanation runs OFFLINE/
ASYNC so it adds no detection latency (design Property 10).
"""
from .explainer import ExplanationTimeout, GnnExplainerBaseline, SubgraphXExplainer
from .flow import NO_PATH, FundFlowTracerImpl
from .queue import ExplanationQueue
from .report import ForensicReporterImpl, report_to_dict, save_report

__all__ = [
    "SubgraphXExplainer",
    "GnnExplainerBaseline",
    "ExplanationTimeout",
    "FundFlowTracerImpl",
    "NO_PATH",
    "ForensicReporterImpl",
    "ExplanationQueue",
    "report_to_dict",
    "save_report",
]
