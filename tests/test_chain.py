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

    mon = LiveMonitor(rpc=None, live_dir=str(tmp_path), model_path=None, log=lambda *_: None)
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


# --------------------------------------------------------------------------- #
# trained detector (bfp.chain.learned) + its place in the monitor
# --------------------------------------------------------------------------- #
def _labelled_rows(n_scenarios: int = 6):
    """Model-view rows + labels from several independent scenarios (no feed needed)."""
    from bfp.chain.learned import model_view

    xs, ys = [], []
    for _ in range(n_scenarios):
        g, users, path, mules, cons = _scenario()
        bad = {g.id_of[a] for a in [*path, *mules, cons]}
        bad |= {i for i, a in enumerate(g.addresses) if a.startswith("bcrt1qpeel")}
        xs.append(model_view(g.features(), g.neighbour_features()))
        ys.append(np.array([int(i in bad) for i in range(g.num_nodes)]))
    return np.concatenate(xs), np.concatenate(ys)


def test_neighbour_features_describe_the_senders():
    from bfp.chain.graph import NEIGHBOUR_FEATURES

    g, users, path, mules, cons = _scenario()
    f = {n: i for i, n in enumerate(NEIGHBOUR_FEATURES)}
    nbr = g.neighbour_features()
    assert nbr.shape == (g.num_nodes, len(NEIGHBOUR_FEATURES))
    # a mule has done nothing yet, but the address that paid it fanned out to 6
    assert all(nbr[g.id_of[m], f["nbr_max_fanout"]] == 6 for m in mules)
    # the consolidation address was paid by 6 addresses that each swept
    assert nbr[g.id_of[cons], f["nbr_swept"]] == 6
    # a peeled-off output was paid by a peel-chain address
    peel = next(i for i, a in enumerate(g.addresses) if a.startswith("bcrt1qpeel"))
    assert nbr[peel, f["nbr_max_peel_len"]] >= 1
    # never paid by anyone (the miner's coinbase address): neutral row
    miner = next(i for i, a in enumerate(g.addresses) if a.startswith("bcrt1qminer"))
    assert list(nbr[miner]) == [0.0, 0.0, 99.0, 0.0]


def test_trained_detector_uses_no_cti_feature_and_generalises(tmp_path):
    from bfp.chain.learned import CTI_FEATURES, MODEL_FEATURES, LearnedChainDetector

    assert not set(CTI_FEATURES) & set(MODEL_FEATURES)
    x, y = _labelled_rows()
    det = LearnedChainDetector().fit(x, y)
    # a fresh chain it has never seen, with NO address on any feed
    g, users, path, mules, cons = _scenario()
    det.graph = g
    assert not g.listed
    bad = det.score([g.id_of[a] for a in [*path[1:], *mules, cons]])
    good = det.score([g.id_of[u] for u in users])
    assert (bad >= det.threshold).mean() >= 0.8, bad
    assert (good < det.threshold).mean() >= 0.9, good
    # listing an address changes nothing: the model cannot see the feed
    before = det.score(range(g.num_nodes))
    g.set_listed({path[0]: "ransomwhere"})
    assert np.allclose(before, det.score(range(g.num_nodes)))   # parallel trees: float order
    expl = det.explain(g.id_of[mules[0]])
    assert expl and {"feature", "label", "value", "contribution"} <= set(expl[0])
    # round trip
    path_ = det.save(str(tmp_path / "m.pkl"))
    again = LearnedChainDetector.load(path_, graph=g)
    assert np.allclose(again.score(range(g.num_nodes)), det.score(range(g.num_nodes)))
    with pytest.raises(RuntimeError):
        LearnedChainDetector().score_view(x[:2])


def test_monitor_uses_the_trained_model_and_reports_both_detectors(tmp_path):
    """No feed entry at all: the rules miss the campaign, the trained model flags it."""
    import csv
    import json

    from bfp.chain._io import write_json
    from bfp.chain.learned import LearnedChainDetector
    from bfp.chain.monitor import LiveMonitor

    x, y = _labelled_rows()
    det = LearnedChainDetector().fit(x, y)
    det.meta = {"train_rows": len(y), "train_campaigns": 6}
    model_path = det.save(str(tmp_path / "chain_model.pkl"))

    g, users, path, mules, cons = _scenario()
    roles = {path[0]: "ransom_address", **{a: f"peel_hop_{i}" for i, a in enumerate(path[1:], 1)},
             **{m: "mule" for m in mules}, cons: "consolidation"}
    write_json(str(tmp_path / "ground_truth.json"), {"campaigns": [{"id": "c1", "roles": roles}]})

    mon = LiveMonitor(rpc=None, live_dir=str(tmp_path), model_path=model_path,
                      log=lambda *_: None)
    assert mon.model is not None
    mon.graph = g
    mon.detector.graph = g
    mon.model.graph = g
    mon._load_feed()
    mon.detector.fit_anomaly()
    ids = list(range(g.num_nodes))
    mon._score_with_model(ids, g.height)
    mon._snapshot(ids, g.height)
    mon._publish()

    state = json.loads((tmp_path / "state.json").read_text())
    assert state["model"]["id"] == "chain_trained_rf" and state["model"]["train_campaigns"] == 6
    by = state["metrics"]["by_detector"]
    assert set(by) == {"rules", "model", "either"}
    assert by["model"]["true_positives"] >= 8          # most of the 11 attacker addresses
    assert by["model"]["true_positives"] > by["rules"]["true_positives"]
    assert state["metrics"]["by_role"]["mule"]["flagged_model"] == len(mules)
    alerts = json.loads((tmp_path / "alerts.json").read_text())
    mule = next(a for a in alerts if a["address"] == mules[0])
    assert "model" in mule["detected_by"] and mule["model_explanation"]
    assert "## Trained model" in mule["report_md"] and "## Detected by" in mule["report_md"]
    # the run is exported as training data: features as scored + ground truth
    with open(tmp_path / "dataset_snapshots.csv", encoding="utf-8") as fh:
        snaps = list(csv.DictReader(fh))
    assert len(snaps) == g.num_nodes
    assert {"height", "address", "role", "campaign", "illicit", "nbr_max_fanout",
            "max_fanout"} <= set(snaps[0])
    assert next(r for r in snaps if r["address"] == mules[0])["campaign"] == "c1"


def test_feed_delay_hides_an_entry_until_it_is_due(tmp_path):
    from bfp.chain._io import write_json
    from bfp.chain.monitor import LiveMonitor

    g, users, path, mules, cons = _scenario()
    write_json(str(tmp_path / "demo_feed.json"), {"entries": [
        {"feed": "ransomwhere", "address": path[0], "family": "DemoLocker (simulated)",
         "category": "ransomware", "listed_at_height": g.height - 2}]})
    late = LiveMonitor(rpc=None, live_dir=str(tmp_path), model_path=None, feed_delay=10,
                       log=lambda *_: None)
    late.graph = g
    assert late._load_feed() is False and not g.listed          # not published yet
    g.height += 8                                               # ... 10 blocks after the ransom
    assert late._load_feed() is True and list(g.listed) == [path[0]]
    assert late._load_feed() is False                           # nothing new
    g.height -= 8
    now = LiveMonitor(rpc=None, live_dir=str(tmp_path), model_path=None, log=lambda *_: None)
    now.graph = g
    assert now._load_feed() is True                             # no delay: listed at once


class _FakeRPC:
    """Just enough of BitcoinRPC for the simulator's control-file logic (no bitcoind)."""
    def for_wallet(self, name):
        return self

    def getblockcount(self):
        return 120


def test_stop_request_ends_campaign_and_turns_off_automatic_ones(tmp_path):
    import json
    import os

    from bfp.chain.simulate import Simulator

    sim = Simulator(_FakeRPC(), attack_at=8, attack_every=40, live_dir=str(tmp_path))
    ctl = tmp_path / "control"
    ctl.mkdir()
    sim.round = 8
    assert sim._attack_requested()                       # automatic campaign due
    sim.campaign = {"id": "campaign-1", "stage": "fanout", "hop": 5,
                    "roles": {"bcrt1qransom": "ransom_address"}, "mules": [{}]}
    (ctl / "attack").write_text("requested")              # a pending request is cancelled too
    sim.stop_campaign()
    assert sim.campaign is None and not sim.auto_campaigns
    assert not (ctl / "attack").exists()
    gt = json.loads((tmp_path / "ground_truth.json").read_text())
    c = gt["campaigns"][0]
    assert c["stage"] == "stopped" and c["stopped_height"] == 120
    assert "finished_height" not in c and "mules" not in c
    assert c["roles"] == {"bcrt1qransom": "ransom_address"}   # its addresses stay labelled
    sim.round = 48                                          # next automatic slot: stays off
    assert not sim._attack_requested()
    (ctl / "attack").write_text("requested")              # Start attack still works on demand
    assert sim._attack_requested() and not os.path.exists(ctl / "attack")
