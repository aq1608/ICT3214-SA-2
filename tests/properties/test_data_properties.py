"""Property-based tests for bfp.data (Member 1).

Properties 1-4 - no temporal leakage, split coverage/disjointness,
canonicalization idempotency, address-index bijection. Plus builder behaviour on
schema-faithful mock raw files (contiguous sorted ids, SchemaError before any
write, reproducibility).
"""
from __future__ import annotations

import os
import shutil

import numpy as np
import pandas as pd
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from bfp.contracts import (
    GraphArtifacts,
    LeakageError,
    Provenance,
    SchemaError,
    validate_graph,
)
from bfp.data import AddressCanonicalizerImpl, BuildConfig, GraphBuilderImpl, SplitRule, \
    SubgraphSplitRule, SubgraphSplitterImpl, TemporalSplitterImpl
from bfp.data import io as dio
from bfp.data.address import AddressCollisionError, InvalidAddressError, \
    is_valid_bitcoin_address, load_address_index
from bfp.data.mock import b58check, make_mock

# --------------------------------------------------------------------------- #
# strategies
# --------------------------------------------------------------------------- #


@st.composite
def temporal_graphs(draw):
    n = draw(st.integers(min_value=12, max_value=150))
    t_max = draw(st.integers(min_value=4, max_value=20))
    t = np.array(draw(st.lists(st.integers(1, t_max), min_size=n, max_size=n)), dtype=np.int32)
    t[:4] = [1, t_max, 2, t_max - 1]  # make sure the range is covered
    y = np.array(draw(st.lists(st.sampled_from([-1, 0, 1]), min_size=n, max_size=n)), dtype=np.int8)
    e = draw(st.integers(0, 3 * n))
    rng = np.random.default_rng(draw(st.integers(0, 2**31 - 1)))
    ei = rng.integers(0, n, size=(2, e)).astype(np.int64)
    return GraphArtifacts(
        edge_index=ei, node_features=np.zeros((n, 3), np.float32), time_step=t, labels=y,
        node_ids=np.arange(n, dtype=np.int64), provenance=np.zeros(n, np.int8))


def _valid_cuts(g):
    lo, hi = int(g.time_step.min()), int(g.time_step.max())
    return st.tuples(st.integers(lo, hi - 2), st.integers(1, hi)).map(
        lambda ab: (ab[0], min(max(ab[0] + 1, ab[1]), hi - 1)))


# --------------------------------------------------------------------------- #
# Property 1 + 2: no temporal leakage; coverage + disjointness
# --------------------------------------------------------------------------- #
@settings(max_examples=150, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(data=st.data())
def test_property_1_2_temporal_split(data):
    g = data.draw(temporal_graphs())
    a, b = data.draw(_valid_cuts(g))
    sp = TemporalSplitterImpl()
    try:
        s = sp.split(g, SplitRule(a, b))
    except LeakageError:
        # only legitimate when some partition would be empty
        lab = g.labels != -1
        t = g.time_step
        assert not ((lab & (t <= a)).any() and (lab & (t > a) & (t <= b)).any()
                    and (lab & (t > b)).any())
        return
    t = g.time_step
    # P1: strictly ordered in time, no look-ahead
    assert t[s.train_nodes].max() <= a < t[s.val_nodes].min()
    assert t[s.val_nodes].max() <= b < t[s.test_nodes].min()
    # P2: disjoint, and together cover exactly the labelled nodes
    parts = [set(s.train_nodes), set(s.val_nodes), set(s.test_nodes)]
    assert not (parts[0] & parts[1] or parts[0] & parts[2] or parts[1] & parts[2])
    assert set().union(*parts) == set(np.flatnonzero(g.labels != -1))
    assert s.seed == 42


@settings(max_examples=80, deadline=None)
@given(data=st.data())
def test_property_1_bad_cut_points_raise(data):
    g = data.draw(temporal_graphs())
    lo, hi = int(g.time_step.min()), int(g.time_step.max())
    a = data.draw(st.integers(lo - 3, hi + 3))
    b = data.draw(st.integers(lo - 3, a))  # b <= a  -> always invalid
    with pytest.raises(LeakageError):
        TemporalSplitterImpl().split(g, SplitRule(a, b))
    with pytest.raises(LeakageError):
        TemporalSplitterImpl().split(g, SplitRule(lo, hi))  # test would be empty


def test_synthetic_nodes_only_in_train(tiny_graph):
    g = GraphArtifacts(
        edge_index=np.zeros((2, 0), np.int64), node_features=np.zeros((6, 2), np.float32),
        time_step=np.array([1, 2, 3, 4, 5, 1], np.int32), labels=np.array([1, 0, 1, 0, 1, 1], np.int8),
        node_ids=np.arange(6, dtype=np.int64),
        provenance=np.array([0, 0, 0, 0, 0, 1], np.int8))
    s = TemporalSplitterImpl().split(g, SplitRule(2, 3))
    assert 5 in s.train_nodes
    late = GraphArtifacts(**{**g.__dict__, "provenance": np.array([0, 0, 0, 0, 1, 0], np.int8)})
    with pytest.raises(LeakageError):
        TemporalSplitterImpl().split(late, SplitRule(2, 3))


# --------------------------------------------------------------------------- #
# Property 3: canonicalization idempotency
# --------------------------------------------------------------------------- #
_canon = AddressCanonicalizerImpl(strict=False, out_path=None)
_strict = AddressCanonicalizerImpl(strict=True, out_path=None)


@st.composite
def bitcoin_addresses(draw):
    payload = bytes([draw(st.sampled_from([0x00, 0x05]))]) + draw(st.binary(min_size=20, max_size=20))
    a = b58check(payload)
    prefix = draw(st.sampled_from(["", " ", "bitcoin:", "BITCOIN:", "bitcoin:bitcoin:"]))
    suffix = draw(st.sampled_from(["", " ", "?amount=0.1", "\n"]))
    return a, prefix + a + suffix


@settings(max_examples=300, deadline=None)
@given(st.text(min_size=1, max_size=60))
def test_property_3_idempotent_any_text(s):
    try:
        c = _canon.canonicalize(s)
    except InvalidAddressError:
        return
    assert _canon.canonicalize(c) == c


@settings(max_examples=200, deadline=None)
@given(bitcoin_addresses())
def test_property_3_bitcoin_roundtrip(pair):
    addr, decorated = pair
    assert is_valid_bitcoin_address(addr)
    for c in (_canon, _strict):
        out = c.canonicalize(decorated)
        assert out == addr                       # base58 is case-preserving
        assert c.canonicalize(out) == out        # idempotent


@pytest.mark.parametrize("canon,raw,expected", [
    (_strict, "BC1QW508D6QEJXTDG4Y5R3ZARVARY0C5XW7KV8F3T4",
     "bc1qw508d6qejxtdg4y5r3zarvary0c5xw7kv8f3t4"),                       # BIP-173 vector
    (_strict, "bc1p0xlxvlhemja6c4dqv22uapctqupfhlxm9h8z3k2e72q4k9hcz7vqzk5jj0",
     "bc1p0xlxvlhemja6c4dqv22uapctqupfhlxm9h8z3k2e72q4k9hcz7vqzk5jj0"),   # BIP-350 (taproot)
    (_canon, " 230425980.0 ", "230425980"),                               # Elliptic txId
    (_canon, "0xD0cC2B24980CBCCA47EF755Da88B220a82291407",
     "0xd0cc2b24980cbcca47ef755da88b220a82291407"),                       # ETH (CryptoScamDB)
])
def test_canonical_examples(canon, raw, expected):
    assert canon.canonicalize(raw) == expected


@pytest.mark.parametrize("bad", [
    "1BvBMSEYstWetqTFn5Au4m4GFg7xJaNVN3",                      # bad Base58Check checksum
    "bc1qw508d6qejxtdg4y5r3zarvary0c5xw7kv8f3t5",              # bad bech32 checksum
    "BC1QW508D6QEJXTDG4Y5R3ZARVARY0C5XW7kV8F3T4",              # mixed case
    "TUCsTq7TofTCJRRoHk6RvhMoS2mJLm5Yzq",                      # TRON, listed as XBT in OFAC
    "0xd0cc2b24980cbcca47ef755da88b220a82291407", "230425980", "", "   ",
])
def test_strict_rejects(bad):
    with pytest.raises(InvalidAddressError):
        _strict.canonicalize(bad)


# --------------------------------------------------------------------------- #
# Property 4: address-index bijection
# --------------------------------------------------------------------------- #
@settings(max_examples=60, deadline=None)
@given(st.lists(bitcoin_addresses(), min_size=1, max_size=40, unique_by=lambda p: p[0]),
       st.data())
def test_property_4_index_bijection(pairs, data):
    keys = [p[1] for p in pairs]  # decorated raw forms
    n = len(keys)
    g = GraphArtifacts(
        edge_index=np.zeros((2, 0), np.int64), node_features=np.zeros((n, 1), np.float32),
        time_step=np.ones(n, np.int32), labels=np.full(n, -1, np.int8),
        node_ids=np.arange(n, dtype=np.int64), provenance=np.zeros(n, np.int8))
    in_feed = data.draw(st.lists(st.sampled_from([p[0] for p in pairs]), max_size=n))
    canon = AddressCanonicalizerImpl(node_keys=keys, out_path=None)
    idx = canon.build_index(g, {"ofac": in_feed + ["not-an-address"], "ransomwhere": []})
    assert len(idx.canonical_address) == len(idx.node_id) == n
    assert len(set(idx.canonical_address)) == n and len(set(idx.node_id)) == n
    # round trip: address -> node -> address
    assert list(canon.lookup(idx, [p[0] for p in pairs])) == list(range(n))
    for a, i, fk in zip(idx.canonical_address, idx.node_id, idx.feed_key):
        assert canon.canonicalize(keys[i]) == a
        assert (fk == "ofac") == (a in set(in_feed))
    assert canon.last_report["feeds"]["ofac"]["invalid"] == 1


def test_index_collision_raises():
    g = GraphArtifacts(
        edge_index=np.zeros((2, 0), np.int64), node_features=np.zeros((2, 1), np.float32),
        time_step=np.ones(2, np.int32), labels=np.zeros(2, np.int8),
        node_ids=np.arange(2, dtype=np.int64), provenance=np.zeros(2, np.int8))
    a = "1BvBMSEYstWetqTFn5Au4m4GFg7xJaNVN2"
    with pytest.raises(AddressCollisionError):
        AddressCanonicalizerImpl(node_keys=[a, "bitcoin:" + a], out_path=None).build_index(g, {})


def test_index_parquet_roundtrip(tmp_path, tiny_graph):
    p = str(tmp_path / "address_index.parquet")
    idx = AddressCanonicalizerImpl(out_path=p).build_index(tiny_graph, {"ofac": []})
    back = load_address_index(p)
    assert list(back.canonical_address) == list(idx.canonical_address)
    assert (back.node_id == idx.node_id).all()
    assert all(x is None for x in back.feed_key)


# --------------------------------------------------------------------------- #
# Builder on schema-faithful mock raw files
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def mock_raw(tmp_path_factory):
    d = tmp_path_factory.mktemp("mock")
    return make_mock(str(d), seed=1, nodes_per_step=40)


@pytest.mark.parametrize("dataset", ["elliptic", "elliptic++", "elliptic++wallets", "elliptic2"])
def test_builder_contract(mock_raw, dataset, tmp_path):
    out = str(tmp_path / "graph")
    b = GraphBuilderImpl()
    g = b.build(mock_raw[dataset], BuildConfig(dataset=dataset, fit_until_t=29, out_dir=out))
    assert validate_graph(g)
    assert (g.node_ids == np.arange(g.num_nodes)).all()
    assert (g.provenance == int(Provenance.REAL)).all()
    assert g.node_features.dtype == np.float32 and np.isfinite(g.node_features).all()
    keys = pd.Series(b.last_build.node_keys)
    num = pd.to_numeric(keys, errors="coerce")
    sorted_keys = num.is_monotonic_increasing if num.notna().all() else keys.is_monotonic_increasing
    assert sorted_keys and keys.is_unique
    # persisted == in-memory
    back = dio.load_graph(out)
    assert dio.graph_fingerprint(back) == dio.graph_fingerprint(g)


def test_builder_reproducible(mock_raw):
    fps = {dio.graph_fingerprint(GraphBuilderImpl().build(
        mock_raw["elliptic"], BuildConfig(dataset="elliptic", fit_until_t=29))) for _ in range(2)}
    assert len(fps) == 1


def test_builder_schema_error_before_write(mock_raw, tmp_path):
    bad = tmp_path / "bad"
    shutil.copytree(mock_raw["elliptic"], bad)
    cls = next(bad.rglob("elliptic_txs_classes.csv"))
    pd.read_csv(cls).rename(columns={"class": "klass"}).to_csv(cls, index=False)
    out = tmp_path / "out"
    with pytest.raises(SchemaError):
        GraphBuilderImpl().build(str(bad), BuildConfig(dataset="elliptic", out_dir=str(out)))
    assert not out.exists()
    # wrong column count in the header-less Kaggle file
    feat = next(bad.rglob("elliptic_txs_features.csv"))
    df = pd.read_csv(feat, header=None)
    df.iloc[:, :-1].to_csv(feat, header=False, index=False)
    pd.read_csv(cls).rename(columns={"klass": "class"}).to_csv(cls, index=False)
    with pytest.raises(SchemaError):
        GraphBuilderImpl().build(str(bad), BuildConfig(dataset="elliptic"))


def test_builder_normalisation_uses_train_window_only(mock_raw):
    b = GraphBuilderImpl()
    g = b.build(mock_raw["elliptic++wallets"],
                BuildConfig(dataset="elliptic++wallets", fit_until_t=20))
    fit = g.time_step <= 20
    mu = g.node_features[fit].mean(axis=0)
    assert np.allclose(mu, 0, atol=1e-3)  # z-scored on the training window ...
    assert b.last_build.meta["stats_fitted_on"] == "time_step <= 20"


def test_wallet_tx_map_and_feeds(mock_raw, tmp_path):
    from bfp.data.feeds import load_feeds

    feeds, meta = load_feeds(mock_raw["feeds"])
    assert set(feeds) == {"ofac", "ransomwhere", "cryptoscamdb"}
    b = GraphBuilderImpl()
    g = b.build(mock_raw["elliptic++wallets"], BuildConfig(dataset="elliptic++wallets"))
    canon = AddressCanonicalizerImpl(node_keys=b.last_build.node_keys, out_path=None)
    idx = canon.build_index(g, feeds)
    rep = canon.last_report
    assert rep["feeds"]["ofac"]["invalid"] == 1          # the deliberately broken SDN row
    assert rep["nodes_with_feed_hit"] > 0                 # sample of feed wallets resolve to node ids
    hit_nodes = canon.lookup(idx, feeds["ransomwhere"])
    assert (hit_nodes >= 0).sum() == rep["feeds"]["ransomwhere"]["matched_nodes"]

    bt = GraphBuilderImpl()
    bt.build(mock_raw["elliptic++"], BuildConfig(dataset="elliptic++"))
    w = bt.last_build.side_tables["wallet_tx_map"]
    assert set(w.columns) == {"address", "node_id", "direction"}
    assert w["node_id"].between(0, bt.last_build.graph.num_nodes - 1).all()


def _xbt_file_rows(path):
    return [line.strip() for line in open(path, encoding="utf-8") if line.strip()]


def test_feeds_read_the_real_file_layouts(mock_raw):
    from bfp.data.feeds import load_feeds

    feeds, meta = load_feeds(mock_raw["feeds"])
    ofac_file = _xbt_file_rows(os.path.join(mock_raw["feeds"], "ofac_sanctioned_addresses_XBT.txt"))
    # CryptoScamDB: `addresses` maps coin -> addresses, so coin names must not leak in
    assert feeds["cryptoscamdb"] and all(is_valid_bitcoin_address(a) for a in feeds["cryptoscamdb"])
    # sdn.xml: read from <id> fields; its XBT rows repeat the text file except the bad row
    assert sum(meta["source_file"] == "sdn.xml") == 2
    assert len(feeds["ofac"]) == len(ofac_file) + 1
    assert len(set(feeds["ofac"])) == len(feeds["ofac"])
    # other chains stay in the context table but are never matched
    eth = meta[meta["currency"] == "ETH"]
    assert set(eth["feed"]) == {"ofac", "cryptoscamdb"}
    assert not {a for v in feeds.values() for a in v} & set(eth["address"])


def test_feeds_keep_what_each_feed_says_about_an_address(mock_raw):
    """SDN entity + programme, Ransomwhere payments, CryptoScamDB subcategory + URL."""
    from bfp.data.feeds import FEED_COLUMNS, load_feeds

    feeds, meta = load_feeds(mock_raw["feeds"])
    assert list(meta.columns) == list(FEED_COLUMNS)
    # every OFAC Bitcoin address is named, although the plain XBT list (read first)
    # has no names: the SDN entry's name / type / programmes are merged in
    ofac = meta[(meta["feed"] == "ofac") & (meta["currency"] == "XBT")]
    assert ofac["family"].notna().all() and ofac["family"].str.startswith("MOCK SANCTIONED").all()
    assert set(ofac["entity_type"]) == {"Entity"} and ofac["programs"].notna().all()
    assert ofac["family"].value_counts().max() == 2          # one entity, several wallets
    assert len(ofac) == len(set(ofac["address"]))            # merged, not duplicated
    # Ransomwhere: satoshi -> BTC, Unix seconds -> ISO dates; no payments -> empty, not 0
    r = meta[meta["feed"] == "ransomwhere"].reset_index(drop=True)
    paid = r[r["n_payments"].notna()]
    assert set(paid["n_payments"]) == {1.0, 2.0} and r["n_payments"].isna().any()
    two = paid[paid["n_payments"] == 2.0].iloc[0]
    assert two["amount_btc"] == pytest.approx(1.5) and two["amount_usd"] == pytest.approx(13500.0)
    assert two["first_seen"] == "2020-05-20T18:40:00Z" and two["last_seen"] == "2020-05-21T18:40:00Z"
    c = meta[(meta["feed"] == "cryptoscamdb") & (meta["currency"] == "BTC")]
    assert (c["subcategory"] == "Fake ICO").all() and c["url"].str.startswith("http://").all()


def test_sdn_names_reach_the_actor_label(mock_raw):
    """An OFAC hit is labelled with the SDN entity, and one entity's wallets share a cluster."""
    from bfp.attribute import ActorClustererImpl, build_feed_context
    from bfp.contracts import FeedHit
    from bfp.data.feeds import load_feeds

    feeds, meta = load_feeds(mock_raw["feeds"])
    ctx = build_feed_context(meta.astype(object).where(meta.notna(), None).to_dict("records"))
    ofac = meta[(meta["feed"] == "ofac") & (meta["currency"] == "XBT")]
    name = ofac["family"].value_counts().index[0]
    wallets = sorted(ofac.loc[ofac["family"] == name, "address"])
    b = GraphBuilderImpl()
    g = b.build(mock_raw["elliptic++wallets"], BuildConfig(dataset="elliptic++wallets"))
    clusters = ActorClustererImpl(context=ctx, link_on_graph=False).cluster(
        [FeedHit(wallet=w, feed="ofac", feed_key=w) for w in wallets], g)
    assert [(c.label, c.wallets) for c in clusters] == [(name, wallets)]


def test_wallet_labels_come_from_the_classes_file(mock_raw):
    raw = mock_raw["elliptic++wallets"]
    assert "class" not in pd.read_csv(os.path.join(raw, "wallets_features.csv"), nrows=1).columns
    b = GraphBuilderImpl()
    g = b.build(raw, BuildConfig(dataset="elliptic++wallets"))
    classes = pd.read_csv(os.path.join(raw, "wallets_classes.csv"), dtype=str)
    want = classes.set_index("address")["class"].map({"1": 1, "2": 0, "unknown": -1})
    assert (want.loc[b.last_build.node_keys].to_numpy() == g.labels).all()


def test_wallet_classes_inside_the_features_file_also_work(mock_raw, tmp_path):
    raw = mock_raw["elliptic++wallets"]
    merged = pd.read_csv(os.path.join(raw, "wallets_features.csv")).merge(
        pd.read_csv(os.path.join(raw, "wallets_classes.csv"), dtype=str), on="address")
    merged.to_csv(tmp_path / "wallets_features.csv", index=False)
    shutil.copy(os.path.join(raw, "AddrAddr_edgelist.csv"), tmp_path)
    combined = GraphBuilderImpl().build(str(tmp_path), BuildConfig(dataset="elliptic++wallets"))
    separate = GraphBuilderImpl().build(raw, BuildConfig(dataset="elliptic++wallets"))
    assert dio.graph_fingerprint(combined) == dio.graph_fingerprint(separate)


def test_actor_edge_lists_are_hashed_as_sources(mock_raw, tmp_path):
    src = tmp_path / "raw"
    shutil.copytree(mock_raw["elliptic"], src)
    for name in ("AddrTx_edgelist.csv", "TxAddr_edgelist.csv"):
        shutil.copy(os.path.join(mock_raw["elliptic++"], name), src)
    b = GraphBuilderImpl()
    b.build(str(src), BuildConfig(dataset="elliptic"))
    assert {"AddrTx_edgelist.csv", "TxAddr_edgelist.csv"} <= set(b.last_build.meta["source_files"])


def test_elliptic2_holds_labelled_subgraph_nodes_only(mock_raw):
    raw = mock_raw["elliptic2"]
    b = GraphBuilderImpl()
    g = b.build(raw, BuildConfig(dataset="elliptic2"))
    members = pd.read_csv(os.path.join(raw, "nodes.csv"))
    background = pd.read_csv(os.path.join(raw, "background_nodes.csv"), usecols=["clId"])
    assert len(background) > g.num_nodes == members["clId"].nunique()
    assert {int(k) for k in b.last_build.node_keys} == set(members["clId"])
    # a licit label has to come from a licit subgraph, so no node is unknown
    assert set(np.unique(g.labels)) == {0, 1}
    table = b.last_build.side_tables["subgraph_membership"]
    assert (table.groupby("node_id")["ccLabel"].max().sort_index().to_numpy() == g.labels).all()


def test_elliptic2_split_keeps_subgraphs_apart(mock_raw):
    b = GraphBuilderImpl()
    g = b.build(mock_raw["elliptic2"], BuildConfig(dataset="elliptic2"))
    membership = b.last_build.side_tables["subgraph_membership"]
    sp = SubgraphSplitterImpl()
    s = sp.split(g, SubgraphSplitRule(0.8, 0.1, 42), membership)
    train, val, test = set(s.train_nodes), set(s.val_nodes), set(s.test_nodes)
    assert train and val and test and not (train & val or train & test or val & test)
    # both classes appear in every partition, and shared nodes are reported
    for part in (train, val, test):
        assert set(g.labels[list(part)]) == {0, 1}
    groups = [set(sp.subgraph_split[k].tolist()) for k in ("train", "val", "test")]
    assert not (groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2])
    excluded = sp.last_report["nodes_excluded_shared_across_splits"]
    assert len(train | val | test) + excluded == g.num_nodes
    # reproducible from the seed
    again = SubgraphSplitterImpl().split(g, SubgraphSplitRule(0.8, 0.1, 42), membership)
    assert (again.train_nodes == s.train_nodes).all()


def test_elliptic2_accepts_text_ids(mock_raw, tmp_path):
    """The published files do not say whether clId / ccId are numbers or hashes."""
    raw = mock_raw["elliptic2"]
    tag = lambda s: "c" + s.astype(str)  # noqa: E731
    for name, cols in (("background_nodes.csv", ["clId"]), ("nodes.csv", ["clId", "ccId"]),
                       ("connected_components.csv", ["ccId"]), ("edges.csv", ["clId1", "clId2", "ccId"])):
        df = pd.read_csv(os.path.join(raw, name))
        df[cols] = df[cols].apply(tag)
        df.to_csv(tmp_path / name, index=False)
    b = GraphBuilderImpl()
    g = b.build(str(tmp_path), BuildConfig(dataset="elliptic2"))
    numeric = GraphBuilderImpl().build(raw, BuildConfig(dataset="elliptic2"))
    assert g.num_nodes == numeric.num_nodes and g.num_edges == numeric.num_edges
    assert g.labels.sum() == numeric.labels.sum()
    s = SubgraphSplitterImpl().split(g, SubgraphSplitRule(0.8, 0.1, 42),
                                     b.last_build.side_tables["subgraph_membership"])
    assert s.train_nodes.size and s.val_nodes.size and s.test_nodes.size


def test_networkx_converter(tiny_graph):
    g = dio.to_networkx(tiny_graph)
    assert g.number_of_nodes() == 4 and g.number_of_edges() == 3
    assert g.nodes[1]["label"] == 1


def test_pyg_converter(tiny_graph):
    pytest.importorskip("torch_geometric")
    from bfp.contracts import SplitAssignment

    split = SplitAssignment(np.array([0, 1]), np.array([3]), np.array([2]), "t", 42)
    data = dio.to_pyg(tiny_graph, split)
    assert data.x.shape == (4, 5) and data.edge_index.shape == (2, 3)
    assert data.train_mask.tolist() == [True, True, False, False]
    assert data.y.tolist() == [0, 1, -1, 0]
