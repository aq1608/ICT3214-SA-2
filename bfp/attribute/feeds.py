"""Feed matching against crypto-IOC feeds.

Honest attribution (design Property 7): a `FeedHit` is returned only when a
wallet's canonical key byte-equals a feed key recorded in the `AddressIndex`;
a wallet with no feed key yields no hit and is recorded as unmatched - matches
are never fabricated. The index is produced by Member 1's
`AddressCanonicalizerImpl.build_index`, which validates feed entries strictly,
so by the time it reaches here each `feed_key` is already a validated,
canonical match (possibly several feeds joined by "|"). See Requirements
7.1-7.3, 7.8, 7.9.

Matching uses the SAME deterministic normalization on the query wallet that
Member 1 used on both nodes and feeds (whitespace-trim + NFC + optional URI
strip), so identical raw addresses always produce identical keys.
"""
from __future__ import annotations

import unicodedata
from typing import Sequence

from bfp.contracts import AddressIndex, FeedHit

__all__ = ["FeedMatcherImpl", "normalize_key"]

# Feeds this matcher understands (any extra feed label in the index still
# matches; this tuple is only used to split a joined "ofac|ransomwhere" key).
_KNOWN_FEEDS = ("ofac", "ransomwhere", "cryptoscamdb")


def normalize_key(address: str) -> str:
    """Deterministic key used on BOTH sides of a match.

    Mirrors Member 1's canonicalization closely enough for byte-equality: strip
    surrounding whitespace and apply Unicode NFC. Base58 case is preserved
    (Bitcoin addresses are case-significant); the index stores keys in the same
    form, so equal raw addresses map to equal keys.
    """
    if address is None:
        return ""
    return unicodedata.normalize("NFC", str(address).strip())


class FeedMatcherImpl:
    """Match flagged wallets against OFAC / Ransomwhere / CryptoScamDB feeds."""

    def __init__(self) -> None:
        self.unmatched: list[str] = []      # wallets with no feed key (honest record)
        self.last_report: dict = {}

    def match(self, wallets: Sequence[str], index: AddressIndex) -> list[FeedHit]:
        """Return a `FeedHit` per (wallet, feed) where the wallet's canonical
        key carries that feed in the index. Wallets with no feed key are
        recorded in `self.unmatched` and produce no hit."""
        # canonical_address -> feed_key string (or None) from the index
        feed_of = {}
        for addr, key in zip(index.canonical_address, index.feed_key):
            feed_of[str(addr)] = (None if key is None else str(key))

        hits: list[FeedHit] = []
        self.unmatched = []
        matched_wallets = set()
        for raw in wallets:
            key = normalize_key(raw)
            feed_key = feed_of.get(key)
            if not feed_key:                         # None or empty -> unattributed
                self.unmatched.append(raw)
                continue
            # a wallet may appear in several feeds ("ofac|ransomwhere")
            for feed in feed_key.split("|"):
                feed = feed.strip()
                if feed:
                    hits.append(FeedHit(wallet=raw, feed=feed, feed_key=key))
                    matched_wallets.add(raw)

        self.last_report = {
            "wallets_checked": len(list(wallets)),
            "wallets_matched": len(matched_wallets),
            "wallets_unmatched": len(self.unmatched),
            "feed_hits": len(hits),
            "by_feed": {f: sum(1 for h in hits if h.feed == f) for f in _KNOWN_FEEDS},
        }
        return hits