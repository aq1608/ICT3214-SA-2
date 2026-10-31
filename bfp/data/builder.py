"""Graph construction from Elliptic / Elliptic++ / Elliptic2 (Member 1)."""
from __future__ import annotations

from dataclasses import dataclass

from bfp.contracts import GraphArtifacts


@dataclass(frozen=True)
class BuildConfig:
    """Configuration for a graph build. Extend as needed."""

    seed: int = 42
    dataset: str = "elliptic"  # "elliptic" | "elliptic++" | "elliptic2"


class GraphBuilderImpl:
    """Ingest raw CSVs and produce validated GraphArtifacts.

    Implements the ``GraphBuilder`` protocol. See design Algorithm 1 and
    Requirements 1.1-1.4, 1.9, 1.10.
    """

    def build(self, raw_dir: str, cfg: BuildConfig) -> GraphArtifacts:
        """Build the graph from the raw dataset directory.

        Must: assign contiguous node ids 0..N-1 in sorted txId order; populate
        features/time_step/labels; mark provenance REAL; validate_graph; raise
        SchemaError (before writing anything) on missing/malformed columns; be
        reproducible under a fixed seed.
        """
        raise NotImplementedError("bfp.data.builder - Member 1")
