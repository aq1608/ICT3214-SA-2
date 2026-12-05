"""Feed context + address normalisation shared by the attribution stages.

The address index says *which* feeds list a wallet; this module adds
*what* the feed says about it (ransomware family, scam domain, category), read
from ``artifacts/feed_addresses.parquet`` with plain pandas - packages may not
import ``bfp.data``.

``normalize_address`` is a light, non-validating mirror of the data layer's canonical
form (strip whitespace / URI scheme / query, fold uniform-case bech32 to lower
case, keep Base58 verbatim). It never *creates* a match: a hit still needs the
result to byte-equal a key that the data layer validated with full checksums.
Integration code can inject the real ``bfp.data`` canonicalizer instead.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Mapping

KNOWN_FEEDS: tuple[str, ...] = ("ofac", "ransomwhere", "cryptoscamdb")

#: Family strings that mean "the feed does not know" - never treated as an actor name.
_NO_FAMILY = frozenset({"", "unlabeled", "unlabelled", "unknown", "none", "nan", "null"})

_URI_SCHEME = re.compile(r"^(?:bitcoin|btc|xbt)\s*:", re.IGNORECASE)
_BECH32_LIKE = re.compile(r"^(?:bc|tb|bcrt)1[0-9a-zA-Z]+$", re.IGNORECASE)


def normalize_address(address: object) -> str | None:
    """Canonical lookup key for ``address``, or ``None`` when nothing is left."""
    if address is None:
        return None
    s = str(address).strip()
    while True:
        m = _URI_SCHEME.match(s)
        if not m:
            break
        s = s[m.end():].strip()
    if "?" in s:
        s = s.split("?", 1)[0].strip()
    if not s:
        return None
    # bech32 is case-insensitive but forbids mixed case: fold only uniform case.
    if _BECH32_LIKE.match(s) and (s == s.lower() or s == s.upper()):
        return s.lower()
    return s


@dataclass(frozen=True)
class FeedRecord:
    """What one feed says about one address."""

    feed: str
    family: str | None     # ransomware family / scam domain / SDN entity, if the feed names one
    category: str | None   # "ransomware" | "Scamming" | "Phishing" | "sanctioned" | ...


def clean_family(value: object) -> str | None:
    """A usable actor name, or ``None`` for blanks and 'Unlabeled'-style placeholders."""
    if value is None:
        return None
    s = str(value).strip()
    return None if s.lower() in _NO_FAMILY else s


FeedContext = Mapping[str, tuple[FeedRecord, ...]]


def build_feed_context(rows: Iterable[Mapping[str, object]]) -> dict[str, tuple[FeedRecord, ...]]:
    """Group feed rows (``feed``, ``address``, ``family``, ``category``) by canonical address.

    Rows from unknown feeds or with an empty address are ignored: feeds are
    untrusted input. Duplicate records collapse to one.
    """
    out: dict[str, set[FeedRecord]] = {}
    for r in rows:
        feed = str(r.get("feed") or "").strip().lower()
        if feed not in KNOWN_FEEDS:
            continue
        key = normalize_address(r.get("address"))
        if key is None:
            continue
        cat = r.get("category")
        cat = None if cat is None or str(cat).strip().lower() in _NO_FAMILY else str(cat).strip()
        out.setdefault(key, set()).add(FeedRecord(feed, clean_family(r.get("family")), cat))
    return {k: tuple(sorted(v, key=lambda x: (x.feed, x.family or "", x.category or "")))
            for k, v in out.items()}


def load_feed_context(path: str = "artifacts/feed_addresses.parquet") -> dict[str, tuple[FeedRecord, ...]]:
    """Read the data layer's ``feed_addresses.parquet`` into a :data:`FeedContext`."""
    import pandas as pd

    df = pd.read_parquet(path)
    df = df.astype(object).where(df.notna(), None)
    return build_feed_context(df.to_dict("records"))
