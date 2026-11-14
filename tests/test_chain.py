"""Live regtest demo (bfp.chain) - offline tests on hand-built blocks (no bitcoind)."""
from __future__ import annotations

import itertools

import numpy as np
import pytest

from bfp.chain.graph import FEATURES, NO_TAINT, LiveAddressGraph, canon
from bfp.chain.detector import ChainRiskDetector

_ids = itertools.count()


def _addr(tag: str) -> str:
    return f"bcrt1q{tag}{next(_ids):04d}".lower()


def _tx(inputs, outputs, coinbase=False):
    """inputs/outputs: [(address, btc)]."""
    vin = [{"coinbase": "00"}] if coinbase else [
        {"txid": "p", "vout": 0, "prevout": {"value": v, "scriptPubKey": {"address": a}}}
        for a, v in inputs]
    vout = [{"n": i, "value": v, "scriptPubKey": {"address": a}} for i, (a, v) in enumerate(outputs)]
    return {"txid": f"tx{next(_ids)}", "vin": vin, "vout": vout}


def _scenario():
    """Background traffic + a ransom -> 3-hop peel -> 6-way fan-out -> sweep."""
    g = LiveAddressGraph()
    miner = _addr("miner")
    users = [_addr("user") for _ in range(30)]
    h = 0
    g.ingest_block({"height": h, "tx": [_tx([], [(miner, 50)], coinbase=True)]})
    # funding + licit payments spread over several blocks (slow re-spends)
    h += 1
    g.ingest_block({"height": h, "tx": [_tx([(miner, 50)], [(u, 1.5) for u in users] + [(_addr("chg"), 4.9)])]})
    for k in range(4):
        h += 3
        txs = []
        for i in range(k, 30, 4):
            payee = users[(i + 7) % 30]
            txs.append(_tx([(users[i], 1.5)], [(payee, 0.4), (_addr("chg"), 1.09)]))
        g.ingest_block({"height": h, "tx": txs})
    victim, ransom = _addr("victim"), _addr("ransom")
    h += 1
    g.ingest_block({"height": h, "tx": [_tx([(victim, 5)], [(ransom, 2.0), (_addr("chg"), 2.99)])]})
    cur, val, path = ransom, 2.0, [ransom]
    for _ in range(3):
        h += 1
        nxt = _addr("hop")
        g.ingest_block({"height": h, "tx": [_tx([(cur, val)], [(nxt, val * 0.92), (_addr("peel"), val * 0.07)])]})
        cur, val = nxt, val * 0.92
        path.append(cur)
    h += 1
    mules = [_addr("mule") for _ in range(6)]
    g.ingest_block({"height": h, "tx": [_tx([(cur, val)], [(m, val / 6) for m in mules])]})
    h += 1
    cons = _addr("cons")
    g.ingest_block({"height": h, "tx": [_tx([(m, val / 6)], [(cons, val / 6 - 1e-4)]) for m in mules]})
    return g, users, path, mules, cons


def test_graph_shapes_and_contract():
    g, users, path, mules, cons = _scenario()
    ga = g.to_graph_artifacts()
    assert ga.node_features.shape == (g.num_nodes, len(FEATURES))
    assert ga.edge_index.shape[0] == 2 and ga.edge_index.shape[1] == g.num_edges
    assert (ga.labels == -1).all() and (ga.provenance == 1).all()
    idx = g.address_index()
    assert len(idx.canonical_address) == g.num_nodes


def test_peel_chain_fanout_and_taint():
    g, users, path, mules, cons = _scenario()
    g.set_listed({path[0]: "ransomwhere"})
    f = {n: i for i, n in enumerate(FEATURES)}
    x = g.features([g.id_of[a] for a in path])
    assert list(x[:, f["peel_chain_len"]][:3]) == [1, 2, 3]
    assert list(x[:, f["taint_hops"]]) == [0, 1, 2, 3]
    assert g.features([g.id_of[path[-1]]])[0, f["max_fanout"]] == 6
    assert g.taint_hops(g.id_of[users[0]]) == NO_TAINT
    cons_f = g.features([g.id_of[cons]])[0]
    assert cons_f[f["n_senders"]] == 6


def test_detector_separates_laundering_from_background():
    g, users, path, mules, cons = _scenario()
    g.set_listed({path[0]: "ransomwhere"})
    det = ChainRiskDetector(g).fit_anomaly()
    bad = det.score([g.id_of[a] for a in path])
    good = det.score([g.id_of[u] for u in users])
    assert ((bad >= 0) & (bad <= 1)).all() and ((good >= 0) & (good <= 1)).all()
    assert (bad >= det.threshold).all(), bad
    assert (good < det.threshold).mean() >= 0.9
    assert det.explain(g.id_of[path[0]])[0]["rule"] == "listed"
    # mules only receive dirty money then sweep: caught via exposure (haircut taint)
    mule_ids = [g.id_of[m] for m in mules]
    assert all(g.dirty_share(i) > 0.99 for i in mule_ids)
    assert (det.score(mule_ids) >= det.threshold).all()
    assert all(g.dirty_share(g.id_of[u]) == 0.0 for u in users)
    with pytest.raises(KeyError):
        det.score([g.num_nodes + 5])


def test_canon_keeps_base58_case():
    assert canon("BCRT1QABC") == "bcrt1qabc"
    assert canon("mipcBbFg9gMiCh81Kj8tqqdgoZub1ZJRfn") == "mipcBbFg9gMiCh81Kj8tqqdgoZub1ZJRfn"
    assert canon("  ") is None


def test_monitor_investigation_end_to_end(tmp_path):
    from bfp.chain._io import write_json
    from bfp.chain.monitor import LiveMonitor

    g, users, path, mules, cons = _scenario()
    write_json(str(tmp_path / "demo_feed.json"), {"entries": [
        {"feed": "ransomwhere", "address": path[0], "family": "DemoLocker (simulated)",
         "category": "ransomware"}]})
    roles = {path[0]: "ransom_address", **{a: f"peel_hop_{i}" for i, a in enumerate(path[1:], 1)},
             **{m: "mule" for m in mules}, cons: "consolidation",
             **{a: "peel_cash_out" for a in g.addresses if a.startswith("bcrt1qpeel")}}
    write_json(str(tmp_path / "ground_truth.json"), {"campaigns": [{"id": "c1", "roles": roles}]})

    mon = LiveMonitor(rpc=None, live_dir=str(tmp_path), log=lambda *_: None)
    mon.graph = g
    mon.detector.graph = g
    mon._load_feed()
    mon.detector.fit_anomaly()
    mon._rescore_watchlist(g.height)
    mon._publish()

    import json
    alerts = json.loads((tmp_path / "alerts.json").read_text())
    by_addr = {a["address"]: a for a in alerts}
    assert path[0] in by_addr
    top = by_addr[path[0]]
    assert top["attribution"] == "DemoLocker (simulated)"
    assert "T1486" in top["attack_techniques"]
    assert top["stix_id"]
    hop = by_addr[path[2]]
    assert hop["linked_to"]["hops"] == 2 and hop["linked_to"]["family"] == "DemoLocker (simulated)"
    state = json.loads((tmp_path / "state.json").read_text())
    assert state["metrics"]["true_positives"] >= 4
    assert state["metrics"]["false_positives"] == 0
    assert np.isfinite(state["edges"])
    # per-stage counts + labelled dataset export
    by_role = state["metrics"]["by_role"]
    assert by_role["ransom_address"] == {"total": 1, "flagged": 1, "illicit": True}
    assert by_role["peel_hop"]["total"] == len(path) - 1
    import csv
    with open(tmp_path / "dataset_addresses.csv", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == g.num_nodes
    ransom = next(r for r in rows if r["address"] == path[0])
    assert ransom["role"] == "ransom_address" and ransom["illicit"] == "1"
    assert ransom["cti_listed"] == "1" and ransom["flagged"] == "1"
    assert any(r["role"] == "normal" and r["illicit"] == "0" for r in rows)
    with open(tmp_path / "dataset_payments.csv", encoding="utf-8") as fh:
        assert sum(1 for _ in csv.DictReader(fh)) == g.num_edges
