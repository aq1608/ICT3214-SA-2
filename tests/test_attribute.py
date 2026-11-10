"""Unit tests for attribution components (Member 5)."""
from __future__ import annotations

import numpy as np
import pytest

from bfp.attribute import (
    ActorClustererImpl,
    AttackMapperImpl,
    FeedMatcherImpl,
    StixExporterImpl,
)
from bfp.contracts import ActorCluster, AddressIndex, FeedHit, StixValidationError


def _index(pairs):
    # pairs: list of (address, feed_key_or_None)
    return AddressIndex(
        canonical_address=np.array([p[0] for p in pairs], dtype=object),
        node_id=np.arange(len(pairs), dtype=np.int64),
        feed_key=np.array([p[1] for p in pairs], dtype=object),
    )


def test_feed_matcher_records_unmatched():
    m = FeedMatcherImpl()
    idx = _index([("1aaa", "ofac"), ("1bbb", None)])
    hits = m.match(["1aaa", "1bbb", "1zzz"], idx)
    assert len(hits) == 1
    assert set(m.unmatched) == {"1bbb", "1zzz"}


def test_feed_matcher_multi_feed_key():
    m = FeedMatcherImpl()
    idx = _index([("1aaa", "ofac|ransomwhere")])
    hits = m.match(["1aaa"], idx)
    assert {h.feed for h in hits} == {"ofac", "ransomwhere"}


def test_clusterer_groups_by_feed_key_and_unattributed():
    hits = [FeedHit("1aaa", "ofac", "1aaa"), FeedHit("1bbb", "ofac", "1aaa")]
    clusters = ActorClustererImpl().cluster(hits, graph=None,
                                            unmatched_wallets=["1ccc"])
    labels = {c.label for c in clusters}
    assert "ofac:1aaa" in labels
    assert None in labels  # the unattributed cluster
    for c in clusters:
        assert len(c.wallets) >= 1  # every cluster non-empty


def test_attack_mapper_rules_and_empty():
    mapper = AttackMapperImpl()
    assert mapper.map_techniques(ActorCluster("ransomwhere:k", "ransomwhere:k", ["1a"])) == ["T1486", "T1657"]
    assert mapper.map_techniques(ActorCluster("u", None, ["1a"])) == []  # unattributed -> none


def test_stix_zero_wallets_raises():
    with pytest.raises(StixValidationError):
        StixExporterImpl().export(ActorCluster("ofac:k", "ofac:k", []), [])


def test_stix_structure():
    actor = ActorCluster("ofac:k", "ofac:k", ["1aaa"], ["T1657"])
    b = StixExporterImpl().export(actor, ["1aaa"])
    types = [o["type"] for o in b["objects"]]
    assert "identity" in types and "cryptocurrency-address" in types
    assert "indicator" in types and "relationship" in types and "attack-pattern" in types
    assert all(o["spec_version"] == "2.1" for o in b["objects"])