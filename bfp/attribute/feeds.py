"""Feed matching against crypto-IOC feeds (Member 5).

Honest attribution: a hit is returned only when the wallet''s canonical feed key
byte-equals a validated feed entry; never fabricate a match (design Property 7).
Feeds are untrusted external data - schema-validate and reject bad entries.
See Requirements 7.1-7.3, 7.8, 7.9.
"""
from __future__ import annotations

from typing import Sequence

from bfp.contracts import AddressIndex, FeedHit


class FeedMatcherImpl:
    """Match flagged wallets against OFAC / Ransomwhere / CryptoScamDB feeds."""

    def match(self, wallets: Sequence[str], index: AddressIndex) -> list[FeedHit]:
        raise NotImplementedError("bfp.attribute.feeds - Member 5")
