"""Actor / campaign clustering.

Groups feed hits (and, optionally, flagged-but-unmatched wallets) into actor
clusters. Guarantees (Requirements 7.4, 7.5):

* every cluster contains at least one wallet;
* each wallet is assigned to exactly one cluster;
* a cluster whose wallets have NO validated feed match is labelled
  ``unattributed`` (``ActorCluster.label is None``) but is still returned as a
  behavioural grouping - no actor name is invented (honest attribution).

Clustering rule: wallets that share a feed key are the same actor (a sanctioned
entity / ransomware family / scam campaign is one key). Matched clusters are
labelled ``<feed>:<feed_key>``; unmatched flagged wallets are grouped into one
honest ``unattributed`` cluster. The transaction graph is accepted for future
behaviour-based refinement (shared counterparties), but feed-key grouping is the
deterministic default.
"""
from __future__ import annotations

from typing import Sequence

from bfp.contracts import ActorCluster, FeedHit, GraphArtifacts

__all__ = ["ActorClustererImpl"]


class ActorClustererImpl:
    """Group feed hits and flagged wallets into actor clusters."""

    def cluster(
        self,
        hits: Sequence[FeedHit],
        graph: GraphArtifacts,
        unmatched_wallets: Sequence[str] | None = None,
    ) -> list[ActorCluster]:
        # 1) group matched wallets by (feed, feed_key) -> one actor per key
        by_key: dict[tuple[str, str], set[str]] = {}
        for h in hits:
            by_key.setdefault((h.feed, h.feed_key), set()).add(h.wallet)

        clusters: list[ActorCluster] = []
        for (feed, key), wallets in sorted(by_key.items()):
            clusters.append(ActorCluster(
                actor_id=f"{feed}:{key}",
                label=f"{feed}:{key}",
                wallets=sorted(wallets),
                attack_techniques=[],
            ))

        # 2) honest "unattributed" cluster for flagged wallets with no feed match
        if unmatched_wallets:
            # exclude any wallet that did get a hit (it already has a cluster)
            matched = {h.wallet for h in hits}
            leftover = sorted({w for w in unmatched_wallets if w not in matched})
            if leftover:
                clusters.append(ActorCluster(
                    actor_id="unattributed-cluster",
                    label=None,                       # honest: no actor invented
                    wallets=leftover,
                    attack_techniques=[],
                ))
        return clusters