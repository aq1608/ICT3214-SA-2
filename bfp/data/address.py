"""Address canonicalization + address_index (Member 1).

Two jobs:

1. :meth:`AddressCanonicalizerImpl.canonicalize` - an *idempotent* normal form
   for anything that can key a node or appear in a CTI feed: real Bitcoin
   addresses (Base58Check / bech32 / bech32m), Ethereum addresses, Elliptic's
   anonymised integer ``txId``, Elliptic2's ``clId``.
2. :meth:`AddressCanonicalizerImpl.build_index` - the bijective
   ``canonical_address <-> node_id`` map, annotated with the CTI feeds each
   address appears in, persisted to ``address_index.parquet`` for Member 5.

Feed entries are *always* validated strictly (real checksum), whatever the
instance's ``strict`` setting, so a typo in a feed is reported rather than
silently indexed. See ``docs/DATA.md`` section 6.
"""
from __future__ import annotations

import hashlib
import os
import re
from typing import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from bfp.contracts import AddressIndex, GraphArtifacts

__all__ = [
    "AddressCanonicalizerImpl",
    "InvalidAddressError",
    "AddressCollisionError",
    "is_valid_bitcoin_address",
    "b58check_decode",
    "bech32_decode",
    "load_address_index",
]


class InvalidAddressError(ValueError):
    """Raised when a string cannot be put into canonical address form."""


class AddressCollisionError(ValueError):
    """Raised when two distinct nodes share one canonical address."""


# --------------------------------------------------------------------------- #
# Base58Check (BTC P2PKH / P2SH)
# --------------------------------------------------------------------------- #
_B58_ALPHABET = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"
_B58_INDEX = {c: i for i, c in enumerate(_B58_ALPHABET)}

#: Base58Check version bytes we accept as Bitcoin mainnet/testnet addresses.
#: 0x00 P2PKH, 0x05 P2SH (mainnet); 0x6f, 0xc4 the testnet equivalents.
_BTC_VERSIONS = frozenset({0x00, 0x05, 0x6F, 0xC4})


def b58encode(payload: bytes) -> str:
    """Base58 encoding with Bitcoin's leading-zero convention."""
    num = int.from_bytes(payload, "big")
    out = ""
    while num:
        num, rem = divmod(num, 58)
        out = _B58_ALPHABET[rem] + out
    return "1" * (len(payload) - len(payload.lstrip(b"\x00"))) + out


def b58decode(s: str) -> bytes | None:
    """Decode Base58, or ``None`` if a character is outside the alphabet."""
    num = 0
    for ch in s:
        i = _B58_INDEX.get(ch)
        if i is None:
            return None
        num = num * 58 + i
    body = num.to_bytes((num.bit_length() + 7) // 8, "big") if num else b""
    pad = len(s) - len(s.lstrip("1"))
    return b"\x00" * pad + body


def b58check_decode(s: str) -> bytes | None:
    """Return the version+payload bytes if the double-SHA256 checksum holds."""
    if not s or len(s) < 5:
        return None
    raw = b58decode(s)
    if raw is None or len(raw) < 5:
        return None
    body, checksum = raw[:-4], raw[-4:]
    if hashlib.sha256(hashlib.sha256(body).digest()).digest()[:4] != checksum:
        return None
    return body


def b58check(payload: bytes) -> str:
    """Encode ``payload`` (version byte + hash) as a Base58Check string."""
    chk = hashlib.sha256(hashlib.sha256(payload).digest()).digest()[:4]
    return b58encode(payload + chk)


# --------------------------------------------------------------------------- #
# bech32 / bech32m (BIP-173 / BIP-350)
# --------------------------------------------------------------------------- #
_BECH32_CHARSET = "qpzry9x8gf2tvdw0s3jn54khce6mua7l"
_BECH32_CONST = 1
_BECH32M_CONST = 0x2BC830A3
_SEGWIT_HRPS = frozenset({"bc", "tb", "bcrt"})


def _bech32_polymod(values: Iterable[int]) -> int:
    gen = (0x3B6A57B2, 0x26508E6D, 0x1EA119FA, 0x3D4233DD, 0x2A1462B3)
    chk = 1
    for v in values:
        top = chk >> 25
        chk = ((chk & 0x1FFFFFF) << 5) ^ v
        for i in range(5):
            chk ^= gen[i] if ((top >> i) & 1) else 0
    return chk


def _bech32_hrp_expand(hrp: str) -> list[int]:
    return [ord(c) >> 5 for c in hrp] + [0] + [ord(c) & 31 for c in hrp]


def bech32_decode(addr: str) -> tuple[str, list[int], str] | None:
    """Decode a bech32/bech32m string into ``(hrp, data, spec)``.

    ``spec`` is ``"bech32"`` or ``"bech32m"``. Mixed case is rejected, as are
    bad checksums, per BIP-173.
    """
    if not addr or len(addr) > 90:
        return None
    if any(ord(c) < 33 or ord(c) > 126 for c in addr):
        return None
    if addr.lower() != addr and addr.upper() != addr:
        return None  # mixed case
    addr = addr.lower()
    pos = addr.rfind("1")
    if pos < 1 or pos + 7 > len(addr):
        return None
    hrp, body = addr[:pos], addr[pos + 1:]
    data = []
    for c in body:
        i = _BECH32_CHARSET.find(c)
        if i < 0:
            return None
        data.append(i)
    const = _bech32_polymod(_bech32_hrp_expand(hrp) + data)
    if const == _BECH32_CONST:
        return hrp, data[:-6], "bech32"
    if const == _BECH32M_CONST:
        return hrp, data[:-6], "bech32m"
    return None


def _convertbits(data: Sequence[int], frombits: int, tobits: int) -> list[int] | None:
    acc = bits = 0
    out: list[int] = []
    maxv = (1 << tobits) - 1
    for value in data:
        if value < 0 or (value >> frombits):
            return None
        acc = (acc << frombits) | value
        bits += frombits
        while bits >= tobits:
            bits -= tobits
            out.append((acc >> bits) & maxv)
    if bits >= frombits or ((acc << (tobits - bits)) & maxv):
        return None  # pad must be zero and short
    return out


def _is_valid_segwit(addr: str) -> bool:
    """BIP-173 / BIP-350 witness-program validation."""
    dec = bech32_decode(addr)
    if dec is None:
        return False
    hrp, data, spec = dec
    if hrp not in _SEGWIT_HRPS or not data:
        return False
    version = data[0]
    program = _convertbits(data[1:], 5, 8)
    if program is None or not 2 <= len(program) <= 40:
        return False
    if version == 0:
        return spec == "bech32" and len(program) in (20, 32)
    return 1 <= version <= 16 and spec == "bech32m"


def is_valid_bitcoin_address(addr: str) -> bool:
    """True for a checksum-valid Bitcoin address (Base58Check or segwit)."""
    if not isinstance(addr, str) or not addr:
        return False
    body = b58check_decode(addr)
    if body is not None and len(body) == 21 and body[0] in _BTC_VERSIONS:
        return True
    return _is_valid_segwit(addr)


# --------------------------------------------------------------------------- #
# canonicalization
# --------------------------------------------------------------------------- #
# "bitcoin:ADDR?amount=0.1" style payment URIs appear in OFAC remarks and
# CryptoScamDB rows; the scheme may be repeated by sloppy copy-paste.
_URI_SCHEME = re.compile(r"^(?:bitcoin|btc|xbt|ethereum|eth|bitcoincash|bch)\s*:", re.IGNORECASE)
_NUMERIC_ID = re.compile(r"^\d+(?:\.0*)?$")
_HEX_ID = re.compile(r"^0x[0-9a-fA-F]+$")
_BECH32_LIKE = re.compile(r"^(?:bc|tb|bcrt)1[0-9a-zA-Z]+$", re.IGNORECASE)


def _strip_decoration(text: str) -> str:
    s = text.strip()
    while True:
        m = _URI_SCHEME.match(s)
        if not m:
            break
        s = s[m.end():].strip()
    if "?" in s:
        s = s.split("?", 1)[0].strip()
    return s


class AddressCanonicalizerImpl:
    """Normalize addresses and build the canonical address <-> node-id index.

    Implements the ``AddressCanonicalizer`` protocol.

    Args:
        strict: reject anything that is not a checksum-valid Bitcoin address.
            Use it for real-address datasets (Elliptic++ wallets) and for every
            CTI feed. With ``strict=False`` (the default) anonymised dataset ids
            are normalized and kept as canonical keys.
        node_keys: raw id of each node in node-id order. Defaults to the node
            ids themselves.
        out_path: where :meth:`build_index` persists the parquet; ``None``
            skips writing.
    """

    def __init__(
        self,
        strict: bool = False,
        node_keys: Sequence[str] | None = None,
        out_path: str | None = "artifacts/address_index.parquet",
    ) -> None:
        self.strict = bool(strict)
        self.node_keys = list(node_keys) if node_keys is not None else None
        self.out_path = out_path
        self.last_report: dict = {}

    # -- canonical form ---------------------------------------------------- #
    def canonicalize(self, address: str) -> str:
        """Idempotent, deterministic canonical form.

        Base58Check is case-sensitive so it is preserved verbatim; bech32 and
        bech32m are lower-cased (BIP-173 defines them as case-insensitive);
        ``0x`` Ethereum addresses are lower-cased; purely numeric dataset ids
        become their plain integer string. Unrecognised input is kept verbatim,
        or rejected when ``strict``.
        """
        if address is None:
            raise InvalidAddressError("address is None")
        s = _strip_decoration(address if isinstance(address, str) else str(address))
        if not s:
            raise InvalidAddressError(f"empty after normalization: {address!r}")

        # bech32 / bech32m - case-insensitive, so fold to lower when it checks out.
        if _BECH32_LIKE.match(s):
            low = s.lower()
            # Only fold a uniform-case string: folding a mixed-case one would
            # invent a different (possibly valid) address, and BIP-173 forbids
            # mixed case anyway.
            if (s == low or s == s.upper()) and _is_valid_segwit(low):
                return low
            if self.strict:
                raise InvalidAddressError(f"not a valid bech32 address: {address!r}")
            return s

        # Base58Check - case-significant, so return exactly what was given.
        body = b58check_decode(s)
        if body is not None and len(body) == 21 and body[0] in _BTC_VERSIONS:
            return s

        if self.strict:
            raise InvalidAddressError(f"not a valid Bitcoin address: {address!r}")

        if _NUMERIC_ID.match(s):          # Elliptic txId / Elliptic2 clId
            return str(int(s.split(".", 1)[0]))
        if _HEX_ID.match(s):              # Ethereum (CryptoScamDB lists them)
            return s.lower()
        return s                          # opaque id, kept verbatim

    def try_canonicalize(self, address: str) -> str | None:
        """:meth:`canonicalize`, or ``None`` when the address is rejected."""
        try:
            return self.canonicalize(address)
        except InvalidAddressError:
            return None

    # -- index ------------------------------------------------------------- #
    def build_index(
        self, graph: GraphArtifacts, feeds: Mapping[str, Sequence[str]]
    ) -> AddressIndex:
        """Build the bijective canonical-address <-> node-id index.

        Raises :class:`AddressCollisionError` when two nodes normalize to the
        same key. Feed entries are validated strictly and summarised in
        :attr:`last_report`.
        """
        n = graph.num_nodes
        keys = (self.node_keys if self.node_keys is not None
                else [str(int(i)) for i in graph.node_ids])
        if len(keys) != n:
            raise ValueError(f"node_keys has {len(keys)} entries for {n} nodes")

        node_of: dict[str, int] = {}
        canonical: list[str] = []
        for i, raw in enumerate(keys):
            c = self.canonicalize(raw)
            if c in node_of:
                raise AddressCollisionError(
                    f"canonical address {c!r} maps to node {node_of[c]} and node {i}")
            node_of[c] = i
            canonical.append(c)

        # Feeds are always checked against a real checksum, never the instance's
        # possibly-lenient mode: a bad feed row must show up in the report.
        feed_canon = self if self.strict else AddressCanonicalizerImpl(strict=True, out_path=None)
        hits: dict[str, list[str]] = {}
        report: dict = {"feeds": {}, "strict_node_keys": self.strict}
        for name in sorted(feeds):
            entries = list(feeds[name])
            valid, invalid = [], 0
            for a in entries:
                c = feed_canon.try_canonicalize(a)
                if c is None:
                    invalid += 1
                else:
                    valid.append(c)
            unique = set(valid)
            matched = sorted(c for c in unique if c in node_of)
            for c in matched:
                hits.setdefault(c, []).append(name)
            report["feeds"][name] = {
                "entries": len(entries),
                "valid_unique": len(unique),
                "invalid": invalid,
                "matched_nodes": len(matched),
            }

        feed_key = np.array(
            ["|".join(hits[c]) if c in hits else None for c in canonical], dtype=object)
        report["nodes_with_feed_hit"] = int(sum(x is not None for x in feed_key))
        self.last_report = report

        index = AddressIndex(
            canonical_address=np.array(canonical, dtype=object),
            node_id=np.ascontiguousarray(graph.node_ids, dtype=np.int64),
            feed_key=feed_key)
        if self.out_path:
            save_address_index(index, self.out_path)
        return index

    def lookup(self, index: AddressIndex, addresses: Iterable[str]) -> np.ndarray:
        """Map addresses to node ids, ``-1`` where the address is not in the graph."""
        node_of = {a: int(i) for a, i in zip(index.canonical_address, index.node_id)}
        out = []
        for a in addresses:
            c = self.try_canonicalize(a)
            out.append(node_of.get(c, -1) if c is not None else -1)
        return np.array(out, dtype=np.int64)


# --------------------------------------------------------------------------- #
# persistence
# --------------------------------------------------------------------------- #
def save_address_index(index: AddressIndex, path: str) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    pd.DataFrame({
        "canonical_address": pd.array([str(a) for a in index.canonical_address], dtype="string"),
        "node_id": np.asarray(index.node_id, dtype=np.int64),
        "feed_key": pd.array([None if v is None else str(v) for v in index.feed_key],
                             dtype="string"),
    }).to_parquet(path, index=False)
    return path


def load_address_index(path: str) -> AddressIndex:
    """Read back an ``address_index.parquet`` (nulls become ``None``)."""
    df = pd.read_parquet(path)
    return AddressIndex(
        canonical_address=np.array([str(a) for a in df["canonical_address"]], dtype=object),
        node_id=np.asarray(df["node_id"], dtype=np.int64),
        feed_key=np.array([None if pd.isna(v) else str(v) for v in df["feed_key"]], dtype=object))
