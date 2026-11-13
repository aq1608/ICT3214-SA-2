"""Headless unit tests for the dashboard data layer (Member 6).

Tests the pure artifact loaders and page registry without launching Streamlit
(Requirement 12.2 missing-stage logic is exercised via the loaders returning
None when an artifact is absent).
"""
from __future__ import annotations

import json
import os

from bfp.dashboard import pages
from bfp.dashboard.app import PAGES


def test_page_registry_complete():
    expected = {"Overview", "Model comparison", "Live stream", "Entity investigation",
                "Fund-flow / explanation", "Synthetic-data validation", "Downloads",
                "Live chain"}
    assert set(PAGES) == expected
    assert all(callable(fn) for fn in PAGES.values())


def test_load_results_reads_json(tmp_path):
    d = tmp_path / "results"
    d.mkdir()
    (d / "random_forest.json").write_text(json.dumps({"model_id": "random_forest", "auprc": 0.72}))
    (d / "graphsage.json").write_text(json.dumps({"model_id": "graphsage", "auprc": 0.80}))
    got = pages.load_results(str(d))
    assert set(got) == {"random_forest", "graphsage"}
    assert got["graphsage"]["auprc"] == 0.80


def test_loaders_return_none_when_missing(tmp_path):
    # missing artifacts -> None, which pages translate into a "stage unavailable" message
    assert pages._load_json(str(tmp_path / "nope.json")) is None
    assert pages.load_results(str(tmp_path / "no_results")) == {}

def test_label_counts_reads_nested_graph_section():
    dr = {"graph": {"label_counts": {"illicit": 3, "licit": 5, "unknown": 7}}}
    assert pages.label_counts(dr) == {"illicit": 3, "licit": 5, "unknown": 7}
    assert pages.label_counts({"label_counts": {"illicit": 1}}) == {"illicit": 1}
    assert pages.label_counts(None) == {}


_MD = """# Forensic reports

```
Forensic report for node 41035
Verdict: ILLICIT (risk=0.975, threshold=0.50)
Actor: UNATTRIBUTED (no feed match; clustered by behaviour)
ATT&CK: (none mapped)
STIX: bundle bundle--abc
Fund-flow: 41035 -> 41705 ; 41035 -> 9
Why flagged: subgraph [40486, 41035, 41705] (fidelity=0.975, sparsity=0.000)
```

```
Forensic report for node 7
Verdict: ILLICIT (risk=0.900, threshold=0.50)
Actor: Lazarus
ATT&CK: T1657, T1588
STIX: (unavailable)
Fund-flow: (no path found)
Why flagged: (explanation unavailable)
```
"""


def test_parse_report_md_recovers_structure():
    got = pages.parse_report_md(_MD)
    assert [r["node_id"] for r in got] == [41035, 7]
    a, b = got
    assert a["actor"] is None and a["risk_score"] == 0.975
    assert a["fund_flow_paths"] == [[41035, 41705], [41035, 9]]
    assert a["explanation_subgraph"] == [40486, 41035, 41705]
    assert a["stix_bundle_id"] == "bundle--abc"
    assert b["actor"] == "Lazarus" and b["attack_techniques"] == ["T1657", "T1588"]
    assert b["fund_flow_paths"] == [] and b["explanation_subgraph"] == []


def test_entity_stix_bundle_slices_by_wallet():
    bundle = {"id": "bundle--x", "objects": [
        {"id": "identity--1", "type": "identity"},
        {"id": "cryptocurrency-address--a", "type": "cryptocurrency-address", "value": "W1"},
        {"id": "indicator--a", "type": "indicator", "pattern": "[x:value = 'W1']"},
        {"id": "relationship--a", "type": "relationship", "relationship_type": "indicates",
         "source_ref": "indicator--a", "target_ref": "identity--1"},
        {"id": "attack-pattern--t", "type": "attack-pattern"},
        {"id": "relationship--u", "type": "relationship", "relationship_type": "uses",
         "source_ref": "identity--1", "target_ref": "attack-pattern--t"},
        {"id": "cryptocurrency-address--b", "type": "cryptocurrency-address", "value": "W2"},
        {"id": "indicator--b", "type": "indicator", "pattern": "[x:value = 'W2']"},
    ]}
    got = pages.entity_stix_bundle(bundle, ["W1"])
    ids = {o["id"] for o in got["objects"]}
    assert ids == {"identity--1", "cryptocurrency-address--a", "indicator--a", "relationship--a",
                   "attack-pattern--t", "relationship--u"}
    assert pages.entity_stix_bundle(bundle, []) is None
    assert pages.entity_stix_bundle(bundle, ["nope"]) is None


def test_explanation_dot_highlights_entity_and_flow():
    report = {"explanation_subgraph": [1, 2, 3], "fund_flow_paths": [[2, 4]]}
    dot = pages.explanation_dot(2, None, report)
    assert dot.startswith("digraph") and '"4"' in dot and '"2" -> "4"' in dot
    assert "penwidth=4" in dot  # selected entity ringed


_MD5 = """# Forensic report - node 41035

**Verdict: ILLICIT** (risk 0.9750, threshold 0.5000)

## Attribution
Actor: **Locky** (cluster `c-1`), named by CTI feed evidence.
Wallets: `1aaa`, `1bbb`

## MITRE ATT&CK
T1486, T1657

## STIX 2.1
Bundle: `bundle--abc`

## Fund flow
1 path(s) to known-illicit / listed nodes; shortest first:
- 41035 -> 41705 (1 hop(s))

## Explanation
Method: SubgraphX. Key subgraph: 3 node(s) [40486, 41035, 41705]
Fidelity 0.812 (prediction drop when removed), sparsity 0.400.

---

# Forensic report - node 7

**Verdict: ILLICIT** (risk 0.9000, threshold 0.5000)

## Attribution
Unattributed: no wallet of this node was matched or clustered.

## MITRE ATT&CK
No technique mapped: no ATT&CK criterion was met by the evidence.

## STIX 2.1
Bundle: unavailable - no wallet-level attribution for this node

## Fund flow
No path: no known-illicit or listed node is reachable within the hop limit.

## Explanation
Explanation unavailable (not computed yet - explanations run offline).
"""


def test_parse_report_md_member5_markdown():
    a, b = pages.parse_report_md(_MD5)
    assert a["node_id"] == 41035 and a["actor"] == "Locky" and a["risk_score"] == 0.975
    assert a["wallets"] == ["1aaa", "1bbb"] and a["attack_techniques"] == ["T1486", "T1657"]
    assert a["stix_bundle_id"] == "bundle--abc"
    assert a["fund_flow_paths"] == [[41035, 41705]]
    assert a["explanation_subgraph"] == [40486, 41035, 41705]
    assert a["fidelity"] == 0.812 and a["sparsity"] == 0.4 and a["explainer"] == "SubgraphX"
    assert b["node_id"] == 7 and b["actor"] is None and b["attack_techniques"] == []
    assert b["stix_bundle_id"] is None and b["fund_flow_paths"] == [] and b["fidelity"] is None


def test_live_graph_dot_marks_listed_and_flagged():
    g = {"nodes": [{"id": 0, "address": "bcrt1qlisted0000", "listed": True, "score": None, "taint_hops": 0},
                   {"id": 1, "address": "bcrt1qflagged000", "listed": False, "score": 0.81, "taint_hops": 1}],
         "edges": [{"src": 0, "dst": 1, "btc": 1.5, "n_tx": 1, "txid": "t"}]}
    dot = pages.live_graph_dot(g, selected="bcrt1qflagged000")
    assert dot.startswith("digraph") and "CTI-listed" in dot and "risk 0.81" in dot
    assert "n0 -> n1" in dot and "penwidth=3" in dot


def test_plain_language_summaries():
    dr = {"graph": {"label_counts": {"illicit": 10, "licit": 90, "unknown": 100}}}
    results = {"random_forest": {"auprc": 0.8, "f1": {"95.0": 0.7, "96.0": 0.6},
                                 "precision": {"95.0": 0.9, "96.0": 0.95},
                                 "recall": {"95.0": 0.6, "96.0": 0.5}}}
    s = pages.overview_summary(dr, results, {"flagged_reports": 25, "attributed": 3})
    assert "200 Bitcoin transactions" in s and "top 5%" in s
    assert "60% of the illicit ones" in s and "90% of its alerts" in s and "3 of them" in s
    assert pages.overview_summary(None, {}, None) is None

    state = {"height": 500, "addresses": 1200, "transactions": 900, "alerts": 12,
             "metrics": {"precision": 0.75, "recall": 1.0, "true_positives": 9,
                         "false_positives": 3, "illicit_addresses_on_chain": 9,
                         "mean_blocks_to_detect": 0.5}}
    s = pages.live_summary(state)
    assert "block **500**" in s and "precision **75%**" in s and "recall **100%**" in s
    assert "3 are false alarms" in s and "0.5 blocks" in s
    assert pages.live_summary({}) is None


def test_every_live_rule_has_a_plain_label():
    from bfp.chain.detector import RULES

    assert set(RULES) | {"anomaly"} <= set(pages.RULE_LABELS)
    for term in ("Precision", "Recall", "AUPRC", "Risk score", "Threshold"):
        assert term in pages.GLOSSARY


def test_live_neighbourhood_limits_graph_to_picked_alert():
    nodes = [{"id": i, "address": f"a{i}", "listed": i == 0, "score": 0.9, "taint_hops": i}
             for i in range(6)]
    edges = [{"src": i, "dst": i + 1, "btc": 1.0, "n_tx": 1, "txid": "t"} for i in range(3)]
    edges.append({"src": 4, "dst": 5, "btc": 1.0, "n_tx": 1, "txid": "t"})   # other campaign
    g = {"nodes": nodes, "edges": edges}
    assert pages.live_neighbourhood(g, "a2", 1) == {1, 2, 3}
    assert pages.live_neighbourhood(g, "a2", 4) == {0, 1, 2, 3}
    assert pages.live_neighbourhood(g, "missing", 2) == set()
    dot = pages.live_graph_dot(g, selected="a2", only={1, 2, 3})
    assert "n1 -> n2" in dot and "n4" not in dot and "fontsize=14" in dot
