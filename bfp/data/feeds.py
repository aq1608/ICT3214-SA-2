"""CTI feed parsing for address alignment (Member 1, shared with Member 5).

Reads whatever ``scripts/fetch_data.py`` downloaded into ``data/raw/feeds`` and
returns the raw address strings per feed, plus a tidy table of every parsed row
with its context (ransomware family, scam category, currency). Canonicalization
and validation are *not* done here - that is
:class:`~bfp.data.address.AddressCanonicalizerImpl`'s job, so that invalid rows
can be counted and reported rather than silently dropped.

Supported files (all optional; a missing file yields an empty feed):

================================== =================================
``sdn.xml``                        OFAC SDN list, digital-currency remarks
``ofac_sanctioned_addresses_XBT.txt`` extracted OFAC XBT list, one per line
``ransomwhere_export.json``        Ransomwhere payment addresses
``cryptoscamdb_urls.yaml``         CryptoScamDB blacklist
================================== =================================
"""
from __future__ import annotations

import json
import os
import re
import xml.etree.ElementTree as ET

import pandas as pd

__all__ = ["FEED_NAMES", "load_feeds"]

#: The three feeds the proposal commits to, in report order.
FEED_NAMES = ("ofac", "ransomwhere", "cryptoscamdb")

# OFAC writes them as: "Digital Currency Address - XBT 1A1zP1eP5Q..."
_SDN_REMARK = re.compile(
    r"Digital\s+Currency\s+Address\s*-\s*([A-Z0-9]+)\s+([1-9A-HJ-NP-Za-km-z]{20,90}|"
    r"(?:bc|tb)1[0-9a-zA-Z]{10,80}|0x[0-9a-fA-F]{40})")


def _rows(records: list[dict]) -> pd.DataFrame:
    cols = ["feed", "address", "currency", "family", "category", "source_file"]
    if not records:
        return pd.DataFrame({c: pd.Series(dtype="string") for c in cols})
    return pd.DataFrame(records).reindex(columns=cols).astype(
        {c: "string" for c in cols})


def _parse_sdn_xml(path: str) -> list[dict]:
    """Pull digital-currency addresses out of the SDN remarks."""
    out = []
    try:
        tree = ET.parse(path)
    except ET.ParseError:
        return out
    base = os.path.basename(path)
    for elem in tree.iter():
        tag = elem.tag.rsplit("}", 1)[-1]
        if tag not in ("remarks", "comment", "Comment"):
            continue
        for currency, address in _SDN_REMARK.findall(elem.text or ""):
            out.append({"feed": "ofac", "address": address, "currency": currency,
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
    """Parse the blacklist YAML; falls back to a line scan without PyYAML."""
    base = os.path.basename(path)
    out = []
    try:
        import yaml

        with open(path, encoding="utf-8", errors="replace") as f:
            doc = yaml.safe_load(f)
        entries = doc if isinstance(doc, list) else (doc or {}).get("entries", [])
        for e in entries:
            if not isinstance(e, dict):
                continue
            addresses = e.get("addresses") or ([e["address"]] if e.get("address") else [])
            for a in addresses:
                out.append({"feed": "cryptoscamdb", "address": str(a),
                            "currency": str(e.get("coin", "BTC")),
                            "family": None if e.get("name") is None else str(e["name"]),
                            "category": str(e.get("category", "scam")), "source_file": base})
        return out
    except ImportError:
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in f:
                m = re.search(r"['\"]?((?:[13][a-km-zA-HJ-NP-Z1-9]{25,34})|"
                              r"(?:bc1[0-9a-z]{10,80})|0x[0-9a-fA-F]{40})['\"]?\s*$", line.strip())
                if m:
                    out.append({"feed": "cryptoscamdb", "address": m.group(1), "currency": "BTC",
                                "family": None, "category": "scam", "source_file": base})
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
    :data:`FEED_NAMES` keys (empty when the file is absent) and ``meta`` is one
    row per parsed entry. Addresses are returned raw, in file order, duplicates
    included, so the alignment report can count them honestly.
    """
    records: list[dict] = []
    if feeds_dir and os.path.isdir(feeds_dir):
        found: dict[str, str] = {}
        for dirpath, _, files in os.walk(feeds_dir):
            for f in sorted(files):
                key = f.lower()
                if key in _PARSERS and key not in found:
                    found[key] = os.path.join(dirpath, f)
        for key in sorted(found):
            records.extend(_PARSERS[key](found[key]))

    addresses: dict[str, list[str]] = {name: [] for name in FEED_NAMES}
    for r in records:
        addresses.setdefault(r["feed"], []).append(r["address"])
    return addresses, _rows(records)
