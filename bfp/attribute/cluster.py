"""Actor / campaign clustering (Member 5).

Every cluster has >=1 wallet; each flagged wallet is in exactly one cluster.
A cluster with no feed match is labelled "unattributed" but still grouped by
on-chain behaviour (no fabricated actor). See Requirements 7.4, 7.5.

Two grouping rules, both deliberately conservative:

1. **CTI**: wallets whose feed records name the same actor (ransomware family,
   scam domain, SDN entity) belong to the same actor. A feed hit without a
   name (e.g. the plain OFAC XBT list) gets its own ``"<feed>-listed"`` label
   and is not merged with other unnamed listings - being on the same list is
   not evidence of being the same actor.
2. **On-chain**: wallets joined by a direct edge in the graph are merged, but
   only when they carry the *same* CTI label (both unattributed, or the same
   actor). A feed label is never propagated to a wallet the feed does not list
   just because the two transacted.

``ActorCluster.label is None`` is the honest "unattributed" outcome; the
``actor_id`` of such a cluster starts with ``"unattributed-"``.
"""
from __future__ import annotations

import hashlib
from typing import Iterable, Mapping, Sequence

import numpy as np

from bfp.contracts import ActorCluster, AddressIndex, FeedHit, GraphArtifacts

from .context import FeedRecord, normalize_address

UNATTRIBUTED = "unattributed"


class _DSU:
    def __init__(self, n: int) -> None:
        self.p = list(range(n))

    def find(self, a: int) -> int:
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)


def _actor_id(prefix: str, wallets: Iterable[str]) -> str:
    digest = hashlib.sha256("\n".join(sorted(wallets)).encode()).hexdigest()[:12]
    return f"{prefix}-{digest}"


class ActorClustererImpl:
    """Group feed hits and flagged wallets into actor clusters.

    Args:
        flagged: wallets the detector flagged. Each ends up in exactly one
            cluster, attributed or not. Feed-hit wallets are always clustered.
        index: address index used to place wallets on the graph for the
            on-chain rule; without it only the CTI rule applies.
        context: canonical address -> feed records (actor names); see
            :func:`~bfp.attribute.context.load_feed_context`.
        link_on_graph: enable the on-chain rule.
    """

    def __init__(
        self,
        flagged: Sequence[str] = (),
        index: AddressIndex | None = None,
        context: Mapping[str, Sequence[FeedRecord]] | None = None,
        link_on_graph: bool = True,
    ) -> None:
        self.flagged = list(flagged)
        self.index = index
        self.context = context or {}
        self.link_on_graph = link_on_graph
        self.last_report: dict = {}

    def _label_of(self, wallet: str, feeds: set[str]) -> str | None:
        if not feeds:
            return None
        names = sorted({r.family for r in self.context.get(wallet, ())
                        if r.family and r.feed in feeds})
        if names:
            return " / ".join(names)
        return " / ".join(f"{f}-listed" for f in sorted(feeds))

    def cluster(
        self, hits: Sequence[FeedHit], graph: GraphArtifacts
    ) -> list[ActorCluster]:
        # --- the wallets to cluster, in a deterministic order ------------- #
        feeds_of: dict[str, set[str]] = {}
        for h in hits:
            feeds_of.setdefault(h.feed_key, set()).add(h.feed)
        wallets: list[str] = sorted(feeds_of)
        known = set(wallets)
        for w in self.flagged:
            key = normalize_address(w)
            if key is not None and key not in known:
                known.add(key)
                wallets.append(key)
        if not wallets:
            self.last_report = {"wallets": 0, "clusters": 0}
            return []
        pos = {w: i for i, w in enumerate(wallets)}
        label = [self._label_of(w, feeds_of.get(w, set())) for w in wallets]
        dsu = _DSU(len(wallets))

        # --- rule 1: same named actor ------------------------------------- #
        first_with: dict[str, int] = {}
        for i, lab in enumerate(label):
            if lab is None or lab.endswith("-listed"):
                continue
            if lab in first_with:
                dsu.union(first_with[lab], i)
            else:
                first_with[lab] = i

        # --- rule 2: direct on-chain link, same label only ----------------- #
        linked_edges = 0
        if self.link_on_graph and self.index is not None and graph.num_edges:
            node_of = dict(zip(np.asarray(self.index.canonical_address, dtype=object).tolist(),
                               np.asarray(self.index.node_id).tolist()))
            local = {int(node_of[w]): pos[w] for w in wallets if w in node_of}
            if len(local) > 1:
                ids = np.fromiter(local.keys(), dtype=np.int64)
                src, dst = graph.edge_index[0], graph.edge_index[1]
                mask = np.isin(src, ids) & np.isin(dst, ids)
                for a, b in zip(src[mask].tolist(), dst[mask].tolist()):
                    i, j = local[int(a)], local[int(b)]
                    if i != j and label[i] == label[j]:
                        dsu.union(i, j)
                        linked_edges += 1

        # --- materialise -------------------------------------------------- #
        groups: dict[int, list[int]] = {}
        for i in range(len(wallets)):
            groups.setdefault(dsu.find(i), []).append(i)
        clusters = []
        for members in groups.values():
            ws = sorted(wallets[i] for i in members)
            lab = label[members[0]]
            prefix = "actor" if lab is not None else UNATTRIBUTED
            clusters.append(ActorCluster(actor_id=_actor_id(prefix, ws), label=lab, wallets=ws))
        clusters.sort(key=lambda c: (c.label is None, c.label or "", -len(c.wallets), c.actor_id))

        attributed = [c for c in clusters if c.label is not None]
        self.last_report = {
            "wallets": len(wallets),
            "clusters": len(clusters),
            "attributed_clusters": len(attributed),
            "unattributed_clusters": len(clusters) - len(attributed),
            "attributed_wallets": sum(len(c.wallets) for c in attributed),
            "on_chain_links_used": linked_edges,
        }
        return clusters
