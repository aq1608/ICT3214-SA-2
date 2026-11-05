"""CTI feed parsing for address alignment (Member 1, shared with Member 5).

Reads whatever ``scripts/fetch_data.py`` downloaded into ``data/raw/feeds`` and
returns the raw Bitcoin address strings per feed, plus a tidy table of every
parsed row, on any chain, with its context (ransomware family, scam category,
currency). Canonicalization and validation are *not* done here - that is
:class:`~bfp.data.address.AddressCanonicalizerImpl`'s job, so that invalid rows
can be counted and reported rather than silently dropped.

Supported files (all optional; a missing file yields an empty feed):

================================== =================================
``sdn.xml``                        OFAC SDN list, digital-currency id fields
``ofac_sanctioned_addresses_XBT.txt`` extracted OFAC XBT list, one per line
``ransomwhere_export.json``        Ransomwhere payment addresses
``cryptoscamdb_urls.yaml``         CryptoScamDB blacklist
================================== =================================
"""
from __future__ import annotations

import json
import os
import xml.etree.ElementTree as ET

import pandas as pd
import yaml

__all__ = ["FEED_NAMES", "load_feeds"]

#: The three feeds the proposal commits to, in report order.
FEED_NAMES = ("ofac", "ransomwhere", "cryptoscamdb")

#: Currency codes meaning Bitcoin. Other chains are kept in the context table
#: but not matched: the graphs are Bitcoin-only, and an ETH address is not an
#: "invalid" Bitcoin address.
_BITCOIN_CODES = frozenset({"XBT", "BTC", "BITCOIN"})

# OFAC writes them as <id><idType>Digital Currency Address - XBT</idType>
# <idNumber>1A1zP1eP5Q...</idNumber></id>
_SDN_ID_PREFIX = "Digital Currency Address - "


def _rows(records: list[dict]) -> pd.DataFrame:
    cols = ["feed", "address", "currency", "family", "category", "source_file"]
    if not records:
        return pd.DataFrame({c: pd.Series(dtype="string") for c in cols})
    return pd.DataFrame(records).reindex(columns=cols).astype(
        {c: "string" for c in cols})


def _parse_sdn_xml(path: str) -> list[dict]:
    """Pull digital-currency addresses out of the SDN ``<id>`` elements."""
    out = []
    try:
        tree = ET.parse(path)
    except ET.ParseError:
        return out
    base = os.path.basename(path)
    for elem in tree.iter():
        if elem.tag.rsplit("}", 1)[-1] != "id":
            continue
        fields = {child.tag.rsplit("}", 1)[-1]: (child.text or "").strip() for child in elem}
        id_type, address = fields.get("idType", ""), fields.get("idNumber", "")
        if id_type.startswith(_SDN_ID_PREFIX) and address:
            out.append({"feed": "ofac", "address": address,
                        "currency": id_type[len(_SDN_ID_PREFIX):].strip(),
                        "family": None, "category": "sanctioned", "source_file": base})
    return out


def _parse_xbt_txt(path: str) -> list[dict]:
    out = []
    base = os.path.basename(path)
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.split("#", 1)[0].strip()
            if line:
                out.append({"feed": "ofac", "address": line, "currency": "XBT",
                            "family": None, "category": "sanctioned", "source_file": base})
    return out


def _parse_ransomwhere(path: str) -> list[dict]:
    with open(path, encoding="utf-8", errors="replace") as f:
        try:
            doc = json.load(f)
        except json.JSONDecodeError:
            return []
    items = doc.get("result", doc) if isinstance(doc, dict) else doc
    if not isinstance(items, list):
        return []
    base = os.path.basename(path)
    out = []
    for it in items:
        if not isinstance(it, dict):
            continue
        address = it.get("address")
        if address:
            out.append({"feed": "ransomwhere", "address": str(address),
                        "currency": str(it.get("blockchain", "bitcoin")),
                        "family": None if it.get("family") is None else str(it["family"]),
                        "category": "ransomware", "source_file": base})
    return out


def _parse_cryptoscamdb(path: str) -> list[dict]:
    """Parse the blacklist YAML, whose ``addresses`` map coin -> list of addresses."""
    base = os.path.basename(path)
    with open(path, encoding="utf-8", errors="replace") as f:
        doc = yaml.safe_load(f)
    out = []
    for e in doc if isinstance(doc, list) else []:
        addresses = e.get("addresses") if isinstance(e, dict) else None
        if not isinstance(addresses, dict):
            continue
        for coin, values in addresses.items():
            for a in values if isinstance(values, list) else [values]:
                if a:
                    out.append({"feed": "cryptoscamdb", "address": str(a), "currency": str(coin),
                                "family": None if e.get("name") is None else str(e["name"]),
                                "category": str(e.get("category", "scam")), "source_file": base})
    return out


_PARSERS = {
    "sdn.xml": _parse_sdn_xml,
    "ofac_sanctioned_addresses_xbt.txt": _parse_xbt_txt,
    "ransomwhere_export.json": _parse_ransomwhere,
    "cryptoscamdb_urls.yaml": _parse_cryptoscamdb,
}


def load_feeds(feeds_dir: str) -> tuple[dict[str, list[str]], pd.DataFrame]:
    """Load every recognised feed file under ``feeds_dir``.

    Returns ``(addresses, meta)`` where ``addresses`` always has all three
    :data:`FEED_NAMES` keys (empty when the file is absent) and holds Bitcoin
    entries only, while ``meta`` is one row per parsed entry on any chain.
    Addresses are returned raw, in file order, so the alignment report can count
    a feed's own repeats and typos honestly. An address already read from another
    file of the same feed is skipped: OFAC's two files list the same wallets.
    """
    records: list[dict] = []
    if feeds_dir and os.path.isdir(feeds_dir):
        found: dict[str, str] = {}
        for dirpath, _, files in os.walk(feeds_dir):
            for f in sorted(files):
                key = f.lower()
                if key in _PARSERS and key not in found:
                    found[key] = os.path.join(dirpath, f)
        seen: set[tuple[str, str]] = set()
        for key in sorted(found):
            rows = _PARSERS[key](found[key])
            records.extend(r for r in rows if (r["feed"], r["address"]) not in seen)
            seen.update((r["feed"], r["address"]) for r in rows)

    addresses: dict[str, list[str]] = {name: [] for name in FEED_NAMES}
    for r in records:
        if r["currency"].upper() in _BITCOIN_CODES:
            addresses.setdefault(r["feed"], []).append(r["address"])
    return addresses, _rows(records)
