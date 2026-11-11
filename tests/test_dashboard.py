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
                "Fund-flow / explanation", "Synthetic-data validation", "Downloads"}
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
