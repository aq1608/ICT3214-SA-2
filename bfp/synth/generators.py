"""Synthetic minority-class generators (Member 2).

Each implements the ``Generator`` protocol: fit(train) then generate(n). Every
produced row MUST be stamped Provenance.SYNTHETIC (design Property 5). Calling
generate() before fit() must raise. See Requirements 3.1-3.4, 3.7.
"""
from __future__ import annotations

from bfp.contracts import GraphArtifacts


class _BaseGenerator:
    """Shared stub base for synthetic generators."""

    name: str = "base"

    def fit(self, train: GraphArtifacts) -> None:
        raise NotImplementedError(f"bfp.synth.{self.name}.fit - Member 2")

    def generate(self, n: int) -> GraphArtifacts:
        raise NotImplementedError(f"bfp.synth.{self.name}.generate - Member 2")


class SmoteGenerator(_BaseGenerator):
    """Tabular SMOTE oversampling for the classical baseline."""

    name = "smote"


class GraphSmoteGenerator(_BaseGenerator):
    """GraphSMOTE - synthesises minority nodes and edges on the graph."""

    name = "graphsmote"


class CtganGenerator(_BaseGenerator):
    """CTGAN (SDV) - GAN synthesis of tabular transaction features."""

    name = "ctgan"


class TvaeGenerator(_BaseGenerator):
    """TVAE (SDV) - VAE synthesis of tabular transaction features."""

    name = "tvae"


class DiGressGenerator(_BaseGenerator):
    """DiGress - discrete denoising diffusion for laundering subgraphs."""

    name = "digress"
