"""Unit tests for attribution components (Member 5 implementation)."""
from __future__ import annotations

import numpy as np
import pytest

from bfp.attribute import (
    ActorClustererImpl,
    AttackMapperImpl,
    FeedMatcherImpl,
    StixExporterImpl,
    attribution_for,
    build_feed_context,
)
from bfp.contracts import ActorCluster, AddressIndex, StixValidationError

W1 = "1BoatSLRHtKNngkdXEeobR76b53LETtpyT"
W2 = "1BvBMSEYstWetqTFn5Au4m4GFg7xJaNVN2"
W3 = "3J98t1WpEZ73CNmQviecrnyiWrnqRhWNLy"


def _index(pairs):
    # pairs: list of (address, feed_key_or_None)
    return AddressIndex(
        canonical_address=np.array([p[0] for p in pairs], dtype=object),
        node_id=np.arange(len(pairs), dtype=np.int64),
        feed_key=np.array([p[1] for p in pairs], dtype=object),
    )


def test_feed_matcher_hits_only_listed_wallets():
    idx = _index([(W1, "ofac"), (W2, None)])
    hits = FeedMatcherImpl().match([W1, W2, W3], idx)
    assert {h.wallet for h in hits} == {W1}


def test_feed_matcher_multi_feed_key():
    idx = _index([(W1, "ofac|ransomwhere")])
    hits = FeedMatcherImpl().match([W1], idx)
    assert {h.feed for h in hits} == {"ofac", "ransomwhere"}


def test_clusterer_attributes_feed_hits_and_keeps_flagged_unattributed():
    idx = _index([(W1, "ransomwhere"), (W2, None)])
    hits = FeedMatcherImpl().match([W1, W2], idx)
    ctx = build_feed_context([{"feed": "ransomwhere", "address": W1,
                               "family": "Locky", "category": "ransomware"}])
    clusters = ActorClustererImpl(flagged=[W1, W2], context=ctx,
                                  link_on_graph=False).cluster(hits, graph=None)
    labels = {c.label for c in clusters}
    assert "Locky" in labels and None in labels
    assert all(c.wallets for c in clusters)

    named = attribution_for([W1], clusters)
    assert named.label == "Locky"
    unnamed = attribution_for([W2], clusters)
    assert unnamed.label is None and unnamed.actor is not None
    nobody = attribution_for([W3], clusters)
    assert nobody.actor is None


def test_attack_mapper_needs_feed_evidence():
    ctx = build_feed_context([{"feed": "ransomwhere", "address": W1,
                               "family": "Locky", "category": "ransomware"}])
    mapper = AttackMapperImpl(ctx)
    techs = mapper.map_techniques(ActorCluster("a", "Locky", [W1]))
    assert "T1486" in techs and "T1657" in techs
    assert AttackMapperImpl().map_techniques(ActorCluster("u", None, [W2])) == []


def test_stix_zero_wallets_raises():
    with pytest.raises((StixValidationError, ValueError)):
        StixExporterImpl().export(ActorCluster("a", "Locky", []), [])


def test_stix_structure():
    actor = ActorCluster("a", "Locky", [W1], ["T1486"])
    b = StixExporterImpl("2024-01-01T00:00:00.000Z").export(actor, [W1])
    types = [o["type"] for o in b["objects"]]
    assert "cryptocurrency-wallet" in types and "indicator" in types
    assert "threat-actor" in types
    assert "relationship" in types and "attack-pattern" in types
    assert all(o.get("spec_version", "2.1") == "2.1" for o in b["objects"])
