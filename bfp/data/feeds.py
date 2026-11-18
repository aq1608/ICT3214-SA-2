"""CTI feed parsing for address alignment (Member 1, shared with Member 5).

Reads whatever ``scripts/fetch_data.py`` downloaded into ``data/raw/feeds`` and
returns the raw Bitcoin address strings per feed, plus a tidy table of every
parsed row, on any chain, with everything the feed says about it: the actor
name (ransomware family, scam site, sanctioned SDN entity), category, and the
feed-specific context - OFAC sanction programmes and entity type, Ransomwhere
payment counts / amounts / dates, CryptoScamDB subcategory and URL.
Canonicalization and validation are *not* done here - that is
:class:`~bfp.data.address.AddressCanonicalizerImpl`'s job, so that invalid rows
can be counted and reported rather than silently dropped.

Supported files (all optional; a missing file yields an empty feed):

================================== =================================
``sdn.xml``                        OFAC SDN list: digital-currency id fields
                                   with the listed entity's name, type and
                                   sanction programmes
``ofac_sanctioned_addresses_XBT.txt`` extracted OFAC XBT list, one per line
``ransomwhere_export.json``        Ransomwhere payment addresses + the ransom
                                   payments each one received
``cryptoscamdb_urls.yaml``         CryptoScamDB blacklist
================================== =================================
"""
from __future__ import annotations

import json
import os
import xml.etree.ElementTree as ET

import pandas as pd
import yaml

__all__ = ["FEED_NAMES", "FEED_COLUMNS", "load_feeds"]

#: The three feeds the proposal commits to, in report order.
FEED_NAMES = ("ofac", "ransomwhere", "cryptoscamdb")

#: Currency codes meaning Bitcoin. Other chains are kept in the context table
#: but not matched: the graphs are Bitcoin-only, and an ETH address is not an
#: "invalid" Bitcoin address.
_BITCOIN_CODES = frozenset({"XBT", "BTC", "BITCOIN"})

# OFAC writes them as <id><idType>Digital Currency Address - XBT</idType>
# <idNumber>1A1zP1eP5Q...</idNumber></id>
_SDN_ID_PREFIX = "Digital Currency Address - "


#: Text columns of the feed table (``feed_addresses.parquet``), in order.
_TEXT_COLS = ("feed", "address", "currency", "family", "category", "source_file",
              "entity_type", "programs", "subcategory", "url", "first_seen", "last_seen")
#: Numeric columns: Ransomwhere payments received by the address.
_NUM_COLS = ("n_payments", "amount_btc", "amount_usd")
#: Every column of the feed table.
#:
#: ``family``       actor name: ransomware family / scam site / SDN entity name
#: ``entity_type``  OFAC ``sdnType`` (Individual / Entity)
#: ``programs``     OFAC sanction programmes, ``"; "``-joined (e.g. ``CYBER2; DPRK3``)
#: ``subcategory``  CryptoScamDB subcategory;  ``url`` the scam site
#: ``n_payments`` / ``amount_btc`` / ``amount_usd`` / ``first_seen`` / ``last_seen``
#:                  Ransomwhere: ransom payments the address received (dates ISO-8601 UTC)
FEED_COLUMNS = _TEXT_COLS + _NUM_COLS


def _rows(records: list[dict]) -> pd.DataFrame:
    if not records:
        df = pd.DataFrame({c: pd.Series(dtype="string") for c in _TEXT_COLS})
        for c in _NUM_COLS:
            df[c] = pd.Series(dtype="float64")
        return df[list(FEED_COLUMNS)]
    df = pd.DataFrame(records).reindex(columns=list(FEED_COLUMNS))
    df = df.astype({c: "string" for c in _TEXT_COLS})
    for c in _NUM_COLS:
        df[c] = pd.to_numeric(df[c], errors="coerce").astype("float64")
    return df


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _sdn_name(fields: dict[str, str]) -> str | None:
    """``LAST, First`` for individuals, the entity name otherwise."""
    last, first = fields.get("lastName", ""), fields.get("firstName", "")
    name = f"{last}, {first}" if last and first else (last or first)
    return name or None


def _sdn_ids(elem, base: str, name=None, entity_type=None, programs=None) -> list[dict]:
    out = []
    for node in elem.iter():
        if _local(node.tag) != "id":
            continue
        fields = {_local(child.tag): (child.text or "").strip() for child in node}
        id_type, address = fields.get("idType", ""), fields.get("idNumber", "")
        if id_type.startswith(_SDN_ID_PREFIX) and address:
            out.append({"feed": "ofac", "address": address,
                        "currency": id_type[len(_SDN_ID_PREFIX):].strip(),
                        "family": name, "category": "sanctioned", "source_file": base,
                        "entity_type": entity_type, "programs": programs})
    return out


def _parse_sdn_xml(path: str) -> list[dict]:
    """Digital-currency addresses of every SDN entry, with who the entry is.

    Each ``<sdnEntry>`` carries the sanctioned party's name, its type and the
    sanction programmes it is listed under; those travel with every address in
    its ``<idList>`` so attribution can name the actor instead of "ofac-listed".
    """
    try:
        tree = ET.parse(path)
    except ET.ParseError:
        return []
    base = os.path.basename(path)
    entries = [e for e in tree.iter() if _local(e.tag) == "sdnEntry"]
    if not entries:  # not the SDN layout: fall back to bare <id> fields
        return _sdn_ids(tree.getroot(), base)
    out = []
    for entry in entries:
        fields = {_local(c.tag): (c.text or "").strip() for c in entry}
        programs = sorted({(p.text or "").strip() for p in entry.iter()
                           if _local(p.tag) == "program" and (p.text or "").strip()})
        out.extend(_sdn_ids(entry, base, name=_sdn_name(fields),
                            entity_type=fields.get("sdnType") or None,
                            programs="; ".join(programs) or None))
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


def _num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _iso_utc(ts) -> str | None:
    """Unix seconds (or an ISO string) -> ``YYYY-MM-DDTHH:MM:SSZ``; None if unusable."""
    import datetime as dt

    if ts is None or isinstance(ts, bool):
        return None
    if _num(ts):
        try:
            return dt.datetime.fromtimestamp(float(ts), dt.timezone.utc).strftime(
                "%Y-%m-%dT%H:%M:%SZ")
        except (OverflowError, OSError, ValueError):
            return None
    return str(ts).strip() or None


def _ransom_payments(it: dict) -> dict:
    """Payments one Ransomwhere address received: count, BTC, USD, first / last date.

    ``transactions[].amount`` is in satoshi and ``.time`` in Unix seconds.
    Malformed entries are skipped, never guessed.
    """
    txs = [t for t in (it.get("transactions") or []) if isinstance(t, dict)]
    if not txs:
        return {}
    sat = [t["amount"] for t in txs if _num(t.get("amount"))]
    usd = [t["amountUSD"] for t in txs if _num(t.get("amountUSD"))]
    times = sorted(t["time"] for t in txs if _num(t.get("time")))
    return {"n_payments": len(txs),
            "amount_btc": sum(sat) / 1e8 if sat else None,
            "amount_usd": float(sum(usd)) if usd else None,
            "first_seen": _iso_utc(times[0]) if times else None,
            "last_seen": _iso_utc(times[-1]) if times else None}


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
                        "category": "ransomware", "source_file": base,
                        **_ransom_payments(it)})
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
                                "category": str(e.get("category", "scam")), "source_file": base,
                                "subcategory": None if e.get("subcategory") is None
                                else str(e["subcategory"]),
                                "url": None if e.get("url") is None else str(e["url"])})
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
    file of the same feed is not repeated - OFAC's two files list the same
    wallets - but whatever the later file adds about it (the SDN entity name and
    programmes, which the plain XBT list lacks) is merged into the first row.
    """
    records: list[dict] = []
    if feeds_dir and os.path.isdir(feeds_dir):
        found: dict[str, str] = {}
        for dirpath, _, files in os.walk(feeds_dir):
            for f in sorted(files):
                key = f.lower()
                if key in _PARSERS and key not in found:
                    found[key] = os.path.join(dirpath, f)
        seen: dict[tuple[str, str], dict] = {}     # first row per address, earlier files
        for key in sorted(found):
            rows = _PARSERS[key](found[key])
            for r in rows:
                first = seen.get((r["feed"], r["address"]))
                if first is None:      # new here; a file's own repeats are kept (and counted)
                    records.append(r)
                    continue
                for col, value in r.items():      # enrich, never overwrite
                    if col != "source_file" and first.get(col) is None and value is not None:
                        first[col] = value
            for r in rows:
                seen.setdefault((r["feed"], r["address"]), r)

    addresses: dict[str, list[str]] = {name: [] for name in FEED_NAMES}
    for r in records:
        if r["currency"].upper() in _BITCOIN_CODES:
            addresses.setdefault(r["feed"], []).append(r["address"])
    return addresses, _rows(records)
