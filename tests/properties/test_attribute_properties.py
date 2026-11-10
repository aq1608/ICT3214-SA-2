"""Property-based tests for attribution (Member 5).

Property 7 - honest attribution: a wallet with no feed key never yields a hit.
Property 6 - STIX schema validity: every exported bundle validates against 2.1.
Validates Requirements 7.1, 7.2, 7.5, 8.1, 8.4.
"""
from __future__ import annotations

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from bfp.attribute import FeedMatcherImpl, StixExporterImpl
from bfp.attribute.stix import stix_schema_valid
from bfp.contracts import ActorCluster, AddressIndex

_addr = st.text(alphabet="123456789abcdefghABCDEFGH", min_size=4, max_size=12)


@settings(max_examples=100, deadline=None)
@given(st.lists(_addr, min_size=1, max_size=20, unique=True),
       st.lists(_addr, min_size=0, max_size=10, unique=True))
def test_property_7_honest_attribution(known, unknown):
    # index knows `known` wallets with a feed key; `unknown` wallets are absent
    known = list(dict.fromkeys(known))
    idx = AddressIndex(
        canonical_address=np.array(known, dtype=object),
        node_id=np.arange(len(known), dtype=np.int64),
        feed_key=np.array(["ofac"] * len(known), dtype=object),
    )
    query = [w for w in unknown if w not in set(known)]
    hits = FeedMatcherImpl().match(query, idx)
    # no wallet absent from the index (no feed key) may produce a hit
    assert hits == []


@settings(max_examples=100, deadline=None)
@given(st.lists(_addr, min_size=1, max_size=15, unique=True),
       st.sampled_from(["ofac", "ransomwhere", "cryptoscamdb"]),
       st.lists(st.sampled_from(["T1657", "T1486", "T1566"]), max_size=3))
def test_property_6_stix_schema_valid(wallets, feed, techniques):
    actor = ActorCluster(actor_id=f"{feed}:k", label=f"{feed}:k",
                         wallets=list(wallets), attack_techniques=list(dict.fromkeys(techniques)))
    bundle = StixExporterImpl().export(actor, wallets)
    assert stix_schema_valid(bundle) is True
    assert bundle["type"] == "bundle"


def test_matched_wallet_yields_hit():
    idx = AddressIndex(
        canonical_address=np.array(["1aaa", "1bbb"], dtype=object),
        node_id=np.array([0, 1], dtype=np.int64),
        feed_key=np.array(["ofac", None], dtype=object),
    )
    hits = FeedMatcherImpl().match(["1aaa", "1bbb"], idx)
    assert len(hits) == 1 and hits[0].wallet == "1aaa" and hits[0].feed == "ofac"