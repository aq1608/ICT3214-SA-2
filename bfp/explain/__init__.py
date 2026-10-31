"""Member 5 - Explainability & forensic reporting.

Wrap the winning detector with SubgraphX (primary) + GNNExplainer (baseline),
trace fund-flow paths, and render forensic reports. Explanation runs OFFLINE/
ASYNC so it adds no detection latency (design Property 10).
"""
from .explainer import GnnExplainerBaseline, SubgraphXExplainer
from .flow import FundFlowTracerImpl
from .queue import ExplanationQueue
from .report import ForensicReporterImpl

__all__ = [
    "SubgraphXExplainer",
    "GnnExplainerBaseline",
    "FundFlowTracerImpl",
    "ForensicReporterImpl",
    "ExplanationQueue",
]
