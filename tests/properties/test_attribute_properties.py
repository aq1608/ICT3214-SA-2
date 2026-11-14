"""Property-based tests for bfp.attribute (Member 5).

Property 6 - every exported STIX bundle is schema-valid STIX 2.1, and invalid
             bundles are rejected with StixValidationError.
Property 7 - honest attribution: a FeedHit exists iff the wallet's canonical
             key byte-equals a validated feed entry; nothing is fabricated.
Plus the clustering / ATT&CK contracts (Requirements 7.4-7.7).
"""
from __future__ import annotations

import copy
import json
import re

import numpy as np
import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st

from bfp.attribute import (
    TECHNIQUES,
    ActorClustererImpl,
    AttackMapperImpl,
    FeedMatcherImpl,
    FeedRecord,
    StixExporterImpl,
    attribution_for,
    build_feed_context,
    coverage_report,
    normalize_address,
    validate_bundle,
)
from bfp.contracts import (
    ActorCluster,
    AddressIndex,
    FeedHit,
    GraphArtifacts,
    Provenance,
    SchemaError,
    StixValidationError,
)

FEEDS = ("ofac", "ransomwhere", "cryptoscamdb")
TS = "2024-01-01T00:00:00.000Z"

_b58 = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"
addresses = st.text(alphabet=_b58, min_size=26, max_size=34).map(lambda s: "1" + s)
feed_keys = st.lists(st.sampled_from(FEEDS), min_size=1, max_size=3, unique=True).map(
    lambda fs: "|".join(sorted(fs)))


@st.composite
def index_and_wallets(draw):
    addrs = draw(st.lists(addresses, min_size=1, max_size=30, unique=True))
    keys = [draw(st.one_of(st.none(), feed_keys)) for _ in addrs]
    outside = draw(st.lists(addresses, max_size=10, unique=True))
    outside = [a for a in outside if a not in addrs]
    pool = addrs + outside
    wallets = draw(st.lists(st.sampled_from(pool), max_size=40))
    index = AddressIndex(np.array(addrs, dtype=object), np.arange(len(addrs), dtype=np.int64),
                         np.array(keys, dtype=object))
    return index, wallets


def _graph(n: int, edges=()) -> GraphArtifacts:
    e = np.array(list(edges), dtype=np.int64).reshape(-1, 2).T if edges else np.zeros((2, 0), np.int64)
    return GraphArtifacts(e, np.zeros((n, 3), np.float32), np.ones(n, np.int32),
                          np.zeros(n, np.int8), np.arange(n, dtype=np.int64),
                          np.full(n, int(Provenance.REAL), np.int8))


# --------------------------------------------------------------------------- #
# Property 7 - honest attribution
# --------------------------------------------------------------------------- #
@settings(max_examples=150, deadline=None)
@given(index_and_wallets())
def test_hit_iff_canonical_key_is_a_validated_feed_entry(data):
    index, wallets = data
    listed = {a: set(k.split("|")) for a, k in zip(index.canonical_address, index.feed_key) if k}
    hits = FeedMatcherImpl().match(wallets, index)

    for h in hits:  # soundness: nothing fabricated
        assert h.feed_key in listed and h.feed in listed[h.feed_key]
        assert normalize_address(h.wallet) == h.feed_key
    expected = {(w, f) for w in wallets if w in listed for f in listed[w]}
    assert {(h.feed_key, h.feed) for h in hits} == expected  # completeness
    assert len(hits) == len(set((h.feed_key, h.feed) for h in hits))  # no duplicates


@settings(max_examples=100, deadline=None)
@given(index_and_wallets())
def test_near_misses_never_match(data):
    index, _ = data
    listed = [a for a, k in zip(index.canonical_address, index.feed_key) if k]
    assume(listed)
    # Base58 is case-sensitive; a one-character change is a different wallet.
    mutated = [a[:-1] + ("2" if a[-1] != "2" else "3") for a in listed]
    swapped = [a.swapcase() for a in listed if a.swapcase() != a]
    hits = FeedMatcherImpl().match(mutated + swapped, index)
    keys = set(index.canonical_address.tolist())
    assert all(h.feed_key in keys for h in hits)
    assert not {h.feed_key for h in hits} - set(mutated + swapped)


def test_feed_entries_cross_check_blocks_a_tampered_index():
    index = AddressIndex(np.array(["1AAA", "1BBB"], dtype=object), np.arange(2),
                         np.array(["ofac", "ransomwhere"], dtype=object))
    hits = FeedMatcherImpl(feed_entries={"ofac": ["1AAA"], "ransomwhere": []}).match(
        ["1AAA", "1BBB"], index)
    assert [(h.feed_key, h.feed) for h in hits] == [("1AAA", "ofac")]


def test_untrusted_index_is_schema_validated():
    m = FeedMatcherImpl()
    bad_len = AddressIndex(np.array(["1A", "1B"], dtype=object), np.arange(2),
                           np.array([None], dtype=object))
    with pytest.raises(SchemaError):
        m.match(["1A"], bad_len)
    dup = AddressIndex(np.array(["1A", "1A"], dtype=object), np.arange(2),
                       np.array(["ofac", "ofac"], dtype=object))
    with pytest.raises(SchemaError):
        m.match(["1A"], dup)
    unknown = AddressIndex(np.array(["1A", "1B"], dtype=object), np.arange(2),
                           np.array(["evilfeed", "ofac|evilfeed"], dtype=object))
    hits = m.match(["1A", "1B"], unknown)
    assert [(h.feed_key, h.feed) for h in hits] == [("1B", "ofac")]
    assert m.last_report["rejected_feed_labels"] == {"evilfeed": 2}
    assert m.last_report["rejected_rows"] == 1


def test_wallet_decoration_is_normalised_not_guessed():
    index = AddressIndex(np.array(["bc1qar0srrr7xfkvy5l643lydnw9re59gtzzwf5mdq", "1AbC"], dtype=object),
                         np.arange(2), np.array(["ofac", "ofac"], dtype=object))
    hits = FeedMatcherImpl().match(
        ["bitcoin:BC1QAR0SRRR7XFKVY5L643LYDNW9RE59GTZZWF5MDQ?amount=1", " 1AbC ", "1abc", None], index)
    assert sorted(h.feed_key for h in hits) == ["1AbC", "bc1qar0srrr7xfkvy5l643lydnw9re59gtzzwf5mdq"]


# --------------------------------------------------------------------------- #
# clustering
# --------------------------------------------------------------------------- #
@settings(max_examples=100, deadline=None)
@given(st.data())
def test_every_flagged_wallet_in_exactly_one_cluster(data):
    addrs = data.draw(st.lists(addresses, min_size=1, max_size=25, unique=True))
    n = len(addrs)
    keys = [data.draw(st.one_of(st.none(), st.sampled_from(FEEDS))) for _ in addrs]
    families = [data.draw(st.one_of(st.none(), st.sampled_from(["Locky", "Ryuk", "Unlabeled"])))
                for _ in addrs]
    edges = data.draw(st.lists(st.tuples(st.integers(0, n - 1), st.integers(0, n - 1)), max_size=40))
    flagged = data.draw(st.lists(st.sampled_from(addrs), max_size=n))

    index = AddressIndex(np.array(addrs, dtype=object), np.arange(n), np.array(keys, dtype=object))
    ctx = build_feed_context({"feed": k, "address": a, "family": f, "category": "ransomware"}
                             for a, k, f in zip(addrs, keys, families) if k)
    hits = FeedMatcherImpl().match(addrs, index)
    clusters = ActorClustererImpl(flagged=flagged, index=index, context=ctx).cluster(
        hits, _graph(n, edges))

    owner: dict[str, str] = {}
    for c in clusters:
        assert c.wallets, "every cluster has >= 1 wallet"
        for w in c.wallets:
            assert w not in owner, "a wallet is in exactly one cluster"
            owner[w] = c.actor_id
    hit_keys = {h.feed_key for h in hits}
    assert set(flagged) | hit_keys == set(owner)
    for c in clusters:
        if c.label is None:  # honest: unattributed clusters hold no feed-listed wallet
            assert not set(c.wallets) & hit_keys
            assert c.actor_id.startswith("unattributed-")
        else:  # and attributed clusters hold only feed-listed wallets
            assert set(c.wallets) <= hit_keys


def test_feed_label_never_spreads_over_an_edge():
    index = AddressIndex(np.array(["1A", "1B", "1C"], dtype=object), np.arange(3),
                         np.array(["ransomwhere", None, None], dtype=object))
    ctx = build_feed_context([{"feed": "ransomwhere", "address": "1A", "family": "Locky",
                               "category": "ransomware"}])
    hits = FeedMatcherImpl().match(["1A", "1B", "1C"], index)
    clusters = ActorClustererImpl(flagged=["1B", "1C"], index=index, context=ctx).cluster(
        hits, _graph(3, [(0, 1), (1, 2)]))
    by_label = {c.label: c.wallets for c in clusters}
    assert by_label == {"Locky": ["1A"], None: ["1B", "1C"]}  # B-C linked on-chain, A kept apart


def test_same_family_merges_and_unnamed_listings_do_not():
    rows = [{"feed": "ransomwhere", "address": a, "family": "Locky", "category": "ransomware"}
            for a in ("1A", "1B")]
    ctx = build_feed_context(rows)
    hits = [FeedHit("1A", "ransomwhere", "1A"), FeedHit("1B", "ransomwhere", "1B"),
            FeedHit("1C", "ofac", "1C"), FeedHit("1D", "ofac", "1D")]
    clusters = ActorClustererImpl(context=ctx).cluster(hits, _graph(1))
    assert sorted((c.label, tuple(c.wallets)) for c in clusters) == [
        ("Locky", ("1A", "1B")), ("ofac-listed", ("1C",)), ("ofac-listed", ("1D",))]


# --------------------------------------------------------------------------- #
# ATT&CK
# --------------------------------------------------------------------------- #
def _ctx(category, feed="cryptoscamdb"):
    return {"1A": (FeedRecord(feed, "x", category),)}


@pytest.mark.parametrize("category,feed,expected", [
    ("ransomware", "ransomwhere", ["T1486", "T1657"]),
    ("Phishing", "cryptoscamdb", ["T1566", "T1657"]),
    ("Scamming", "cryptoscamdb", ["T1657"]),
    ("sanctioned", "ofac", []),
])
def test_attack_mapping_follows_criteria(category, feed, expected):
    mapper = AttackMapperImpl(_ctx(category, feed))
    assert mapper.map_techniques(ActorCluster("a", "x", ["1A"])) == expected


def test_no_evidence_means_no_technique():
    mapper = AttackMapperImpl({})
    assert mapper.map_techniques(ActorCluster("unattributed-1", None, ["1A"])) == []
    assert AttackMapperImpl.NO_TECHNIQUE in mapper.last_rationale


# --------------------------------------------------------------------------- #
# Property 6 - STIX 2.1 validity
# --------------------------------------------------------------------------- #
actors = st.builds(
    lambda label, ws, techs: ActorCluster(f"actor-{abs(hash((label, tuple(ws)))) % 10**8}",
                                          label, ws, techs),
    st.one_of(st.none(), st.text(min_size=1, max_size=30)),
    st.lists(addresses, min_size=1, max_size=8, unique=True),
    st.lists(st.sampled_from(sorted(TECHNIQUES)), max_size=3, unique=True),
)
_UUID_ID = re.compile(r"^[a-z0-9-]+--[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")


@settings(max_examples=60, deadline=None)
@given(actors)
def test_stix_bundle_is_valid_and_complete(actor):
    bundle = StixExporterImpl(TS).export(actor, actor.wallets)
    validate_bundle(bundle)  # raises if invalid
    objs = bundle["objects"]
    by_type: dict[str, list] = {}
    for o in objs:
        assert _UUID_ID.match(o["id"]) and o["id"].startswith(o["type"] + "--")
        assert o["spec_version"] == "2.1"
        by_type.setdefault(o["type"], []).append(o)
    w, t = len(actor.wallets), len(actor.attack_techniques)
    assert len(by_type["cryptocurrency-wallet"]) == w
    assert len(by_type["indicator"]) == w
    assert len(by_type["threat-actor"]) == 1
    assert len(by_type.get("attack-pattern", [])) == t
    rels = by_type["relationship"]
    assert sum(r["relationship_type"] == "indicates" for r in rels) == w
    assert sum(r["relationship_type"] == "uses" for r in rels) == t
    ta = by_type["threat-actor"][0]
    assert ta["threat_actor_types"] == (["unknown"] if actor.label is None else ["criminal"])
    # deterministic: same input -> byte-identical bundle
    again = StixExporterImpl(TS).export(actor, list(reversed(actor.wallets)))
    assert json.dumps(again, sort_keys=True) == json.dumps(bundle, sort_keys=True)


@pytest.mark.parametrize("corrupt", [
    lambda b: b["objects"][1].update(spec_version="2.0"),
    lambda b: b["objects"][1].update(id="threat-actor--not-a-uuid"),
    lambda b: b["objects"][3].update(pattern="no brackets"),
    lambda b: b["objects"][4].update(target_ref="threat-actor--00000000-0000-4000-8000-000000000000"),
    lambda b: b["objects"][1].pop("name"),
    lambda b: b["objects"][1].update(created="yesterday"),
    lambda b: b["objects"].append(copy.deepcopy(b["objects"][0])),
    lambda b: b.update(objects=[]),
])
def test_invalid_bundles_are_rejected(corrupt):
    actor = ActorCluster("actor-1", "Locky", ["1AAAAAAAAAAAAAAAAAAAAAAAAAA"], ["T1486"])
    bundle = StixExporterImpl(TS).export(actor, actor.wallets)
    corrupt(bundle)
    with pytest.raises(StixValidationError):
        validate_bundle(bundle)


def test_zero_wallet_cluster_raises():
    with pytest.raises(ValueError):
        StixExporterImpl(TS).export(ActorCluster("actor-1", "x", []), [])


def test_bundle_is_accepted_by_python_stix2():
    stix2 = pytest.importorskip("stix2")
    actor = ActorCluster("actor-1", "Locky", ["1AAAAAAAAAAAAAAAAAAAAAAAAAA"], ["T1486", "T1657"])
    parsed = stix2.parse(json.dumps(StixExporterImpl(TS).export(actor, actor.wallets)),
                         allow_custom=True)
    assert len(parsed.objects) == 2 + 3 + 2 * 2


# --------------------------------------------------------------------------- #
# attribution + coverage
# --------------------------------------------------------------------------- #
def test_attribution_prefers_attributed_cluster_and_is_honest_otherwise():
    named = ActorCluster("actor-1", "Locky", ["1A"], ["T1486"])
    unnamed = ActorCluster("unattributed-1", None, ["1B", "1C"])
    a = attribution_for(["1A", "1B"], [unnamed, named])
    assert a.actor is named and a.label == "Locky" and a.wallets == ["1A"]
    b = attribution_for(["1C"], [unnamed, named])
    assert b.actor is unnamed and b.label is None
    c = attribution_for(["1Z"], [unnamed, named])
    assert c.actor is None and c.label is None


def test_coverage_counts_only_flagged_hits():
    hits = [FeedHit("1A", "ofac", "1A"), FeedHit("1Z", "ransomwhere", "1Z")]
    clusters = [ActorCluster("actor-1", "ofac-listed", ["1A"]),
                ActorCluster("unattributed-1", None, ["1B"])]
    rep = coverage_report(["1A", "1B", "1C", "1D"], hits, clusters, feed_wallets_in_graph=2)
    assert rep["flagged_wallets"] == 4 and rep["flagged_with_feed_hit"] == 1
    assert rep["coverage"] == 0.25 and rep["flagged_hits_per_feed"] == {"ofac": 1}
    assert rep["feed_wallets_flagged"] == 1
