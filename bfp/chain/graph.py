"""Incremental address (wallet) graph built from live Bitcoin blocks.

Nodes are addresses, edges are "funds moved from input address a to output
address b" within one transaction - the same framing as the Elliptic++ wallet
graph Member 1 uses for attribution. Blocks are read with
``getblock <hash> 3`` (inputs carry their ``prevout``), so no wallet or
address index is needed on the node.

Per-address behavioural features (see ``FEATURES``) are kept up to date as
blocks arrive and exported as a ``GraphArtifacts`` + ``AddressIndex`` so the
existing attribution / fund-flow / report stages run unchanged.

Only ``bfp.contracts`` is imported (package rule).
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Iterable, Mapping

import numpy as np

from bfp.contracts import AddressIndex, GraphArtifacts

__all__ = ["LiveAddressGraph", "FEATURES", "NEIGHBOUR_FEATURES", "NO_TAINT",
           "PEEL_SMALL_FRACTION", "canon"]

#: Feature order of ``LiveAddressGraph.features()`` / ``GraphArtifacts.node_features``.
FEATURES: tuple[str, ...] = (
    "n_recv_tx",        # transactions paying this address
    "n_spend_tx",       # transactions spending from this address
    "btc_in",           # total received (BTC)
    "btc_out",          # total spent (BTC)
    "min_hold_blocks",  # fastest receive -> spend turnaround (99 = never spent)
    "n_senders",        # distinct counterparties that paid it
    "n_receivers",      # distinct counterparties it paid
    "max_fanout",       # most distinct recipients in one spend
    "peel_chain_len",   # length of the peel chain this address extends (0 = none)
    "sweep",            # 1 if it ever moved everything to a single address
    "taint_hops",       # hops downstream of a CTI-listed address (99 = none)
    "dirty_share",      # share of received value tracing back to a listed address (haircut taint)
)
#: One-hop context of an address: what the addresses that paid it look like.
#: Kept apart from ``FEATURES`` (whose width the rule detector and the exported
#: ``GraphArtifacts`` rely on); used by the trained detector (``bfp.chain.learned``).
NEIGHBOUR_FEATURES: tuple[str, ...] = (
    "nbr_max_peel_len",  # longest peel chain among its senders (0 = none)
    "nbr_max_fanout",    # widest single-payment fan-out among its senders
    "nbr_min_hold",      # fastest receive -> spend turnaround among its senders (99 = n/a)
    "nbr_swept",         # how many of its senders swept everything onward
)
NO_TAINT = 99
NEVER = 99
PEEL_SMALL_FRACTION = 0.25    # peel tx: 1 input address, 2 outputs, small one <= 25%
MAX_TAINT_HOPS = 10
MAX_TX_PER_ADDR = 25


@dataclass
class _Addr:
    first_height: int
    n_recv: int = 0
    n_spend: int = 0
    in_sats: int = 0
    out_sats: int = 0
    last_recv_height: int = -1
    min_hold: int = NEVER
    senders: set = field(default_factory=set)
    receivers: set = field(default_factory=set)
    max_fanout: int = 0
    peel_len: int = 0          # longest peel chain ending with a peel *by* this address
    chain_in: int = 0          # peel hops that led *into* this address
    sweep: bool = False
    coinbase: bool = False
    txids: deque = field(default_factory=lambda: deque(maxlen=MAX_TX_PER_ADDR))


class LiveAddressGraph:
    """Address graph that grows block by block."""

    def __init__(self) -> None:
        self.addresses: list[str] = []
        self.id_of: dict[str, int] = {}
        self._a: list[_Addr] = []
        self._edges: dict[tuple[int, int], list] = {}   # (src, dst) -> [sats, n_tx, last_txid]
        self.height = -1
        self.n_tx = 0
        self._taint = np.zeros(0, dtype=np.int32)
        self._dirty = np.zeros(0, dtype=np.float64)
        self._txs: list[tuple[dict, list]] = []         # (inputs {nid: sats}, outputs [(nid, sats)]) in chain order
        self.listed: dict[str, str] = {}                # canonical address -> feed name

    # ------------------------------------------------------------------ #
    # ingest
    # ------------------------------------------------------------------ #
    def _node(self, addr: str, height: int) -> int:
        nid = self.id_of.get(addr)
        if nid is None:
            nid = len(self.addresses)
            self.id_of[addr] = nid
            self.addresses.append(addr)
            self._a.append(_Addr(first_height=height))
        return nid

    def ingest_block(self, block: Mapping, height: int | None = None) -> set[int]:
        """Add one ``getblock(hash, 3)`` result; return the node ids it touched."""
        h = int(block.get("height", height if height is not None else self.height + 1))
        touched: set[int] = set()
        for tx in block.get("tx", []):
            touched |= self.ingest_tx(tx, h)
        self.height = max(self.height, h)
        return touched

    def ingest_tx(self, tx: Mapping, height: int) -> set[int]:
        txid = str(tx.get("txid", ""))
        outs: list[tuple[int, int]] = []
        for o in tx.get("vout", []):
            addr = _address(o.get("scriptPubKey"))
            if addr is None:
                continue                      # OP_RETURN / non-standard: no address node
            outs.append((self._node(addr, height), _sats(o.get("value", 0))))

        vin = tx.get("vin", [])
        is_coinbase = any("coinbase" in i for i in vin)
        in_val: dict[int, int] = {}
        if not is_coinbase:
            for i in vin:
                prev = i.get("prevout") or {}
                addr = _address(prev.get("scriptPubKey"))
                if addr is None:
                    continue
                nid = self._node(addr, height)
                in_val[nid] = in_val.get(nid, 0) + _sats(prev.get("value", 0))

        self.n_tx += 1
        self._txs.append((dict(in_val), list(outs)))
        touched = set(in_val) | {b for b, _ in outs}
        ins = set(in_val)

        # --- spenders ---------------------------------------------------- #
        non_self = [(b, v) for b, v in outs if b not in ins]
        recipients = {b for b, _ in non_self}
        distinct_outs = {b for b, _ in outs}
        for a, v in in_val.items():
            s = self._a[a]
            s.n_spend += 1
            s.out_sats += v
            if s.last_recv_height >= 0:
                s.min_hold = min(s.min_hold, max(0, height - s.last_recv_height))
            s.max_fanout = max(s.max_fanout, len(recipients))
            s.receivers |= recipients
            s.txids.append(txid)
            if len(ins) == 1 and len(distinct_outs) == 1 and recipients:
                s.sweep = True

        # --- peel-chain step: 1 input address, 2 outputs, small one <= 25% --- #
        if len(ins) == 1 and len(outs) == 2 and len(distinct_outs) == 2:
            (a,) = tuple(ins)
            (b1, v1), (b2, v2) = outs
            total = v1 + v2
            small_v, big = (v1, b2) if v1 <= v2 else (v2, b1)
            if total > 0 and small_v <= PEEL_SMALL_FRACTION * total and big != a:
                sa = self._a[a]
                length = sa.chain_in + 1
                sa.peel_len = max(sa.peel_len, length)
                sb = self._a[big]
                sb.chain_in = max(sb.chain_in, length)

        # --- receivers --------------------------------------------------- #
        for b, v in outs:
            s = self._a[b]
            if b in ins:
                continue                       # change back to an input address
            s.n_recv += 1
            s.in_sats += v
            s.last_recv_height = height
            s.senders |= ins
            s.coinbase = s.coinbase or is_coinbase
            s.txids.append(txid)

        # --- edges ------------------------------------------------------- #
        for a in ins:
            for b, v in non_self:
                e = self._edges.setdefault((a, b), [0, 0, txid])
                e[0] += v
                e[1] += 1
                e[2] = txid
        return touched

    # ------------------------------------------------------------------ #
    # threat-intel taint
    # ------------------------------------------------------------------ #
    def set_listed(self, listed: Mapping[str, str]) -> None:
        """``{address: feed}`` from the CTI feed; recomputes downstream taint."""
        self.listed = {canon(k): str(v) for k, v in listed.items() if canon(k)}
        self.recompute_taint()

    def recompute_taint(self) -> None:
        n = self.num_nodes
        taint = np.full(n, NO_TAINT, dtype=np.int32)
        frontier = [self.id_of[a] for a in self.listed if a in self.id_of]
        for s in frontier:
            taint[s] = 0
        out = self._out_adj()
        hop = 0
        while frontier and hop < MAX_TAINT_HOPS:
            hop += 1
            nxt = []
            for u in frontier:
                for v in out.get(u, ()):
                    if taint[v] > hop:
                        taint[v] = hop
                        nxt.append(v)
            frontier = nxt
        self._taint = taint
        self._dirty = self._haircut()

    def _haircut(self) -> np.ndarray:
        """Haircut taint: replay txs in order; each output inherits the dirty fraction
        of the value that funded it. Listed addresses are 100% dirty."""
        n = self.num_nodes
        dirty_in = np.zeros(n, dtype=np.float64)
        recv = np.zeros(n, dtype=np.float64)
        listed = np.zeros(n, dtype=bool)
        for a in self.listed:
            if a in self.id_of:
                listed[self.id_of[a]] = True
        if not listed.any():
            return np.zeros(n, dtype=np.float64)
        for ins, outs in self._txs:
            total = sum(ins.values())
            if total > 0:
                d = 0.0
                for a, v in ins.items():
                    ratio = 1.0 if listed[a] else (min(1.0, dirty_in[a] / recv[a]) if recv[a] else 0.0)
                    d += v * ratio
                frac = d / total
            else:
                frac = 0.0
            for b, v in outs:
                if b in ins:
                    continue
                recv[b] += v
                dirty_in[b] += v * frac
        share = np.divide(dirty_in, recv, out=np.zeros(n), where=recv > 0)
        share[listed] = 1.0
        return share

    def dirty_share(self, nid: int) -> float:
        return float(self._dirty[nid]) if nid < len(self._dirty) else 0.0

    def _out_adj(self) -> dict[int, list[int]]:
        adj: dict[int, list[int]] = {}
        for a, b in self._edges:
            adj.setdefault(a, []).append(b)
        return adj

    def taint_hops(self, nid: int) -> int:
        return int(self._taint[nid]) if nid < len(self._taint) else NO_TAINT

    # ------------------------------------------------------------------ #
    # exports
    # ------------------------------------------------------------------ #
    @property
    def num_nodes(self) -> int:
        return len(self.addresses)

    @property
    def num_edges(self) -> int:
        return len(self._edges)

    def features(self, node_ids: Iterable[int] | None = None) -> np.ndarray:
        if len(self._taint) != self.num_nodes or len(self._dirty) != self.num_nodes:
            self.recompute_taint()
        ids = range(self.num_nodes) if node_ids is None else node_ids
        rows = []
        for i in ids:
            s = self._a[int(i)]
            rows.append((s.n_recv, s.n_spend, s.in_sats / 1e8, s.out_sats / 1e8,
                         s.min_hold, len(s.senders), len(s.receivers), s.max_fanout,
                         s.peel_len, 1.0 if s.sweep else 0.0, int(self._taint[int(i)]),
                         float(self._dirty[int(i)]) if int(i) < len(self._dirty) else 0.0))
        return np.asarray(rows, dtype=np.float32).reshape(-1, len(FEATURES))

    def neighbour_features(self, node_ids: Iterable[int] | None = None) -> np.ndarray:
        """Sender context per address, columns as in :data:`NEIGHBOUR_FEATURES`.

        Behaviour only - nothing here depends on the CTI feed.
        """
        ids = range(self.num_nodes) if node_ids is None else node_ids
        rows = []
        for i in ids:
            senders = [self._a[j] for j in self._a[int(i)].senders]
            if not senders:
                rows.append((0.0, 0.0, float(NEVER), 0.0))
                continue
            rows.append((max(s.peel_len for s in senders), max(s.max_fanout for s in senders),
                         min(s.min_hold for s in senders), sum(1 for s in senders if s.sweep)))
        return np.asarray(rows, dtype=np.float32).reshape(-1, len(NEIGHBOUR_FEATURES))

    def first_height(self, nid: int) -> int:
        return int(self._a[nid].first_height)

    def is_coinbase(self, nid: int) -> bool:
        return self._a[nid].coinbase

    def txids(self, nid: int) -> list[str]:
        return list(self._a[nid].txids)

    def edge_list(self) -> list[tuple[int, int, int, int, str]]:
        """``(src, dst, sats, n_tx, last_txid)`` for every edge."""
        return [(a, b, e[0], e[1], e[2]) for (a, b), e in self._edges.items()]

    def to_graph_artifacts(self) -> GraphArtifacts:
        n = self.num_nodes
        if self._edges:
            ei = np.asarray(list(self._edges.keys()), dtype=np.int64).T
        else:
            ei = np.zeros((2, 0), dtype=np.int64)
        return GraphArtifacts(
            edge_index=ei,
            node_features=self.features(),
            time_step=np.asarray([s.first_height for s in self._a], dtype=np.int32),
            labels=np.full(n, -1, dtype=np.int8),          # no ground truth on a live chain
            node_ids=np.arange(n, dtype=np.int64),
            provenance=np.ones(n, dtype=np.int8),           # SYNTHETIC: simulator-generated chain
        )

    def address_index(self) -> AddressIndex:
        return AddressIndex(
            canonical_address=np.asarray(self.addresses, dtype=object),
            node_id=np.arange(self.num_nodes, dtype=np.int64),
            feed_key=np.asarray([self.listed.get(a) for a in self.addresses], dtype=object),
        )


def _address(spk) -> str | None:
    if not spk:
        return None
    addr = spk.get("address")
    if addr is None:
        addrs = spk.get("addresses")      # pre-v22 field name
        addr = addrs[0] if addrs else None
    return canon(addr)


def canon(addr) -> str | None:
    """Canonical address key: bech32 folded to lower case, Base58 kept verbatim."""
    if addr is None:
        return None
    s = str(addr).strip()
    if not s:
        return None
    low = s.lower()
    if low.startswith(("bc1", "tb1", "bcrt1")) and (s == low or s == s.upper()):
        return low
    return s


def _sats(value) -> int:
    from decimal import Decimal
    return int((Decimal(str(value)) * 100_000_000).to_integral_value())
