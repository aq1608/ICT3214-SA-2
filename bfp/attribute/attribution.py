"""Per-node attribution + coverage numbers (Member 5).

``attribution_for`` turns the clusters into the :class:`Attribution` shown for
one flagged node (a wallet, or a transaction through its input/output
wallets). ``coverage_report`` produces the honest attribution-coverage figures
the evaluation reports: feeds are sparse, so most flags are unattributed.
"""
from __future__ import annotations

from typing import Mapping, Sequence

from bfp.contracts import ActorCluster, Attribution, FeedHit

from .context import normalize_address


def attribution_for(wallets: Sequence[str], clusters: Sequence[ActorCluster]) -> Attribution:
    """The attribution of a node whose wallets are ``wallets``.

    Picks the attributed cluster covering most of the node's wallets (ties by
    label, then id); falls back to an unattributed cluster; returns an empty
    ``Attribution(actor=None, ...)`` when none of the wallets was clustered.
    """
    keys = {k for k in (normalize_address(w) for w in wallets) if k}
    best: tuple | None = None
    for c in clusters:
        overlap = keys.intersection(c.wallets)
        if not overlap:
            continue
        rank = (c.label is not None, len(overlap), c.label or "", c.actor_id)
        if best is None or rank > best[0]:
            best = (rank, c, sorted(overlap))
    if best is None:
        return Attribution(actor=None, label=None, attack_techniques=[], wallets=sorted(keys))
    _, c, overlap = best
    return Attribution(actor=c, label=c.label, attack_techniques=list(c.attack_techniques),
                       wallets=overlap)


def coverage_report(
    flagged: Sequence[str],
    hits: Sequence[FeedHit],
    clusters: Sequence[ActorCluster],
    feed_wallets_in_graph: int | None = None,
) -> Mapping[str, object]:
    """Attribution coverage of the flagged wallets.

    ``feed_wallets_in_graph``: how many feed-listed wallets exist in the graph
    at all, so the report can also say how many of them the detector flagged.
    """
    flagged_keys = {k for k in (normalize_address(w) for w in flagged) if k}
    hit_keys = {h.feed_key for h in hits}
    attributed_flagged = flagged_keys & hit_keys
    per_feed: dict[str, int] = {}
    for h in hits:
        if h.feed_key in flagged_keys:
            per_feed[h.feed] = per_feed.get(h.feed, 0) + 1
    attributed = [c for c in clusters if c.label is not None]
    out = {
        "flagged_wallets": len(flagged_keys),
        "flagged_with_feed_hit": len(attributed_flagged),
        "coverage": (len(attributed_flagged) / len(flagged_keys)) if flagged_keys else 0.0,
        "flagged_hits_per_feed": dict(sorted(per_feed.items())),
        "clusters": len(clusters),
        "attributed_clusters": len(attributed),
        "unattributed_clusters": len(clusters) - len(attributed),
        "with_attack_technique": sum(bool(c.attack_techniques) for c in clusters),
    }
    if feed_wallets_in_graph is not None:
        out["feed_wallets_in_graph"] = feed_wallets_in_graph
        out["feed_wallets_flagged"] = len(attributed_flagged)
    return out
