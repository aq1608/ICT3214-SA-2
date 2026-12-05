"""Feed matching against crypto-IOC feeds.

Honest attribution: a hit is returned only when the wallet''s canonical feed key
byte-equals a validated feed entry; never fabricate a match (design Property 7).
Feeds are untrusted external data - schema-validate and reject bad entries.
See Requirements 7.1-7.3, 7.8, 7.9.

The validated feed entries are the ``AddressIndex`` rows whose ``feed_key`` is
set: the data layer builds that column only from feed entries that passed full
Base58Check / bech32 checksum validation. ``feed_key`` is a ``|``-joined list
of feed names (``"ofac|ransomwhere"``). A wallet matching such a row yields one
:class:`FeedHit` per feed named, with ``FeedHit.feed_key`` = the canonical key
that matched and ``FeedHit.wallet`` = the wallet string as given.
"""
from __future__ import annotations

from typing import Callable, Iterable, Mapping, Sequence

import numpy as np

from bfp.contracts import AddressIndex, FeedHit, SchemaError

from .context import KNOWN_FEEDS, normalize_address


class FeedMatcherImpl:
    """Match flagged wallets against OFAC / Ransomwhere / CryptoScamDB feeds.

    Args:
        canonicalize: maps a wallet string to its canonical key, returning
            ``None`` (or raising ``ValueError``) to reject it. Defaults to
            :func:`~bfp.attribute.context.normalize_address`; integration code
            may pass the data layer's ``AddressCanonicalizerImpl().try_canonicalize``.
        feeds: feed names accepted from the index; any other name is rejected
            and counted in :attr:`last_report`.
        feed_entries: optional second source of truth, ``{feed: canonical
            addresses}``. When given, a hit also requires the key to be in that
            feed's set - so a tampered or stale index cannot create a hit.
    """

    def __init__(
        self,
        canonicalize: Callable[[str], str | None] | None = None,
        feeds: Iterable[str] = KNOWN_FEEDS,
        feed_entries: Mapping[str, Iterable[str]] | None = None,
    ) -> None:
        self._canonicalize = canonicalize or normalize_address
        self.feeds = frozenset(f.lower() for f in feeds)
        self.feed_entries = (
            None if feed_entries is None
            else {f.lower(): frozenset(v) for f, v in feed_entries.items()})
        self.last_report: dict = {}
        self._table_src: AddressIndex | None = None
        self._table: dict[str, tuple[str, ...]] = {}
        self._table_report: dict = {}

    # ------------------------------------------------------------------ #
    def _canon(self, wallet: object) -> str | None:
        if wallet is None:
            return None
        try:
            key = self._canonicalize(str(wallet))
        except ValueError:
            return None
        return key if isinstance(key, str) and key else None

    def _validated_table(self, index: AddressIndex) -> dict[str, tuple[str, ...]]:
        """``{canonical key: feeds}`` for every feed-listed row, schema-checked."""
        if index is self._table_src:
            return self._table
        addr = np.asarray(index.canonical_address, dtype=object)
        node = np.asarray(index.node_id)
        fkey = np.asarray(index.feed_key, dtype=object)
        if not (addr.ndim == node.ndim == fkey.ndim == 1) or not (len(addr) == len(node) == len(fkey)):
            raise SchemaError("AddressIndex columns must be 1-D and of equal length")

        report = {"index_rows": int(len(addr)), "feed_rows": 0,
                  "rejected_rows": 0, "rejected_feed_labels": {}}
        table: dict[str, tuple[str, ...]] = {}
        listed = np.flatnonzero(np.array([v is not None for v in fkey], dtype=bool))
        for i in listed:
            raw, key = fkey[i], addr[i]
            if not isinstance(raw, str) or not isinstance(key, str) or not key:
                report["rejected_rows"] += 1
                continue
            names = []
            for part in raw.split("|"):
                name = part.strip().lower()
                if name in self.feeds:
                    names.append(name)
                else:
                    bad = report["rejected_feed_labels"]
                    bad[part] = bad.get(part, 0) + 1
            if not names:
                report["rejected_rows"] += 1
                continue
            if key in table:  # the index is meant to be bijective
                raise SchemaError(f"AddressIndex lists canonical address {key!r} twice")
            table[key] = tuple(sorted(set(names)))
            report["feed_rows"] += 1

        self._table_src, self._table, self._table_report = index, table, report
        return table

    # ------------------------------------------------------------------ #
    def match(self, wallets: Sequence[str], index: AddressIndex) -> list[FeedHit]:
        table = self._validated_table(index)
        hits: list[FeedHit] = []
        seen: set[tuple[str, str]] = set()
        rejected = 0
        per_feed = {f: 0 for f in sorted(self.feeds)}
        for wallet in wallets:
            key = self._canon(wallet)
            if key is None:
                rejected += 1
                continue
            for feed in table.get(key, ()):
                if self.feed_entries is not None and key not in self.feed_entries.get(feed, ()):
                    continue
                if (key, feed) in seen:
                    continue
                seen.add((key, feed))
                hits.append(FeedHit(wallet=str(wallet), feed=feed, feed_key=key))
                per_feed[feed] = per_feed.get(feed, 0) + 1

        matched = {h.feed_key for h in hits}
        self.last_report = {
            **self._table_report,
            "wallets_queried": len(wallets),
            "wallets_rejected": rejected,
            "wallets_matched": len(matched),
            "hits_per_feed": per_feed,
        }
        return hits
