"""Actor / campaign clustering (Member 5).

Every cluster has >=1 wallet; each flagged wallet is in exactly one cluster.
A cluster with no feed match is labelled "unattributed" but still grouped by
on-chain behaviour (no fabricated actor). See Requirements 7.4, 7.5.
"""
from __future__ import annotations

from typing import Sequence

from bfp.contracts import ActorCluster, FeedHit, GraphArtifacts


class ActorClustererImpl:
    """Group feed hits and flagged wallets into actor clusters."""

    def cluster(
        self, hits: Sequence[FeedHit], graph: GraphArtifacts
    ) -> list[ActorCluster]:
        raise NotImplementedError("bfp.attribute.cluster - Member 5")
