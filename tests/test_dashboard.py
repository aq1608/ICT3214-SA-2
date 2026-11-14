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
                "Live chain", "Wallets", "Reproduce", "Demo control"}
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


# --------------------------------------------------------------------------- #
# helpers added for the second round of dashboard improvements
# --------------------------------------------------------------------------- #
def test_method_names_and_pass_marks():
    assert pages.method_name("digress") == "DiGress"
    assert pages.method_name("graphsmote") == "GraphSMOTE"
    assert pages.method_name("other") == "other"
    assert pages.pass_mark(True) == "✅ pass"
    assert pages.pass_mark(False) == "❌ fail"
    assert pages.pass_mark(None) == "—"   # not applicable is distinct from fail


def test_staleness_seconds():
    from datetime import datetime, timezone

    now = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
    assert pages.staleness_s("2026-01-01T11:59:00+00:00", now) == 60.0
    assert pages.staleness_s("2026-01-01T11:00:00Z", now) == 3600.0
    assert pages.staleness_s(None, now) is None
    assert pages.staleness_s("not a date", now) is None
    assert pages._ago(30) == "30 s" and pages._ago(600) == "10 min"


def test_entity_rows_flatten_reports():
    rows = pages.entity_rows([
        {"node_id": 7, "risk_score": 0.9, "time_step": 35, "actor": None,
         "wallets_in": ["1aaa"], "wallets_out": ["1bbb", "1ccc"], "explainer": "SubgraphX",
         "fidelity": 0.8, "fund_flow_paths": [[7, 8]]},
        {"node_id": 9, "risk_score": 0.6, "actor": "Locky"}])
    assert rows[0]["attribution"] == "unattributed" and rows[0]["money trail"] == "yes"
    assert rows[0]["wallets"] == "1 in → 2 out"
    assert rows[1]["attribution"] == "Locky" and rows[1]["money trail"] == "no"
    assert rows[1]["wallets"] == "-"


def test_pr_curve_summary_and_loader(tmp_path):
    import numpy as np
    import pytest

    pytest.importorskip("sklearn")
    from bfp.eval.curves import pr_curve_summary, save_curve

    y = np.array([0, 0, 1, 1, 0, 1, -1])
    s = np.array([0.1, 0.4, 0.35, 0.8, 0.2, 0.9, 0.5])
    c = pr_curve_summary(y, s, threshold=0.5, model_id="m")
    assert c["n"] == 6 and c["positives"] == 3          # the unlabelled row is dropped
    assert c["confusion"] == {"tp": 2, "fp": 0, "fn": 1, "tn": 3}
    assert len(c["precision"]) == len(c["recall"]) and 0 < c["auprc"] <= 1
    save_curve(c, str(tmp_path))
    assert set(pages.load_curves(str(tmp_path))) == {"m"}
    with pytest.raises(ValueError):
        pr_curve_summary([1, 1], [0.2, 0.3])


# --------------------------------------------------------------------------- #
# headless page rendering (Streamlit AppTest): every page must render without
# raising, both with no artifacts at all and with the repository's artifacts
# --------------------------------------------------------------------------- #
_PAGE_FUNCS = ["overview", "model_comparison", "live_stream", "entity_investigation",
               "fund_flow_view", "synthetic_validation", "downloads", "live_chain",
               "wallets", "reproduce", "demo_control"]


def _render(fn: str):
    import pytest

    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_string(f"from bfp.dashboard import pages\npages.{fn}()\n",
                             default_timeout=60)
    at.session_state["live_auto"] = False      # Live chain: no 3 s auto-refresh loop in tests
    at.session_state["ctl_auto"] = False       # Demo control: same
    at.run()
    return at


def test_every_page_renders_without_artifacts(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)                # artifact paths are relative: nothing exists
    for fn in _PAGE_FUNCS:
        at = _render(fn)
        assert not at.exception, f"{fn}: {at.exception}"
        text = " ".join(e.value for e in [*at.info, *at.warning])
        if fn != "reproduce":       # Reproduce always renders (commands + diagram)
            assert "unavailable" in text.lower() or "no artifacts" in text.lower(), fn


def test_every_page_renders_with_repo_artifacts(monkeypatch):
    import pytest

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if not os.path.isdir(os.path.join(root, "artifacts", "results")):
        pytest.skip("no artifacts/results in this checkout")
    monkeypatch.chdir(root)
    for fn in _PAGE_FUNCS:
        at = _render(fn)
        assert not at.exception, f"{fn}: {at.exception}"


def test_serve_selects_navigation_strategy():
    import pytest

    pytest.importorskip("streamlit")
    from bfp.dashboard import serve

    try:  # Streamlit 1.40.x (the version the Docker image pins)
        from streamlit.runtime.pages_manager import (PagesManager, PagesStrategyV1,
                                                     PagesStrategyV2)
    except ImportError:
        # newer Streamlit dropped the legacy pages/ strategy, so there is nothing
        # to select; the helper must then be a harmless no-op
        serve._prefer_navigation_strategy()
        return

    old = PagesManager.DefaultStrategy
    try:
        PagesManager.DefaultStrategy = PagesStrategyV1
        serve._prefer_navigation_strategy()
        assert PagesManager.DefaultStrategy is PagesStrategyV2
    finally:
        PagesManager.DefaultStrategy = old


def test_select_winner_never_uses_test_scores_when_validation_exists():
    results = {"a": {"auprc": 0.9, "val_auprc": 0.5},     # best on TEST
               "b": {"auprc": 0.7, "val_auprc": 0.8}}     # best on VALIDATION
    mid, _, how = pages.select_winner(results, winner={})
    assert mid == "b" and "validation" in how
    mid, _, how = pages.select_winner(results, winner={"model_id": "a",
                                                       "selected_on": "val_auprc"})
    assert mid == "a" and how == "selected on validation AUPRC"   # winner.json wins
    mid, _, how = pages.select_winner({"a": {"auprc": 0.9}, "b": {"auprc": 0.7}}, winner={})
    assert mid == "a" and "test" in how                              # last resort, labelled
    assert pages.select_winner({}, winner={}) is None


def test_augmentation_table_deltas():
    real = {"rf": {"auprc": 0.70, "val_auprc": 0.9}}
    aug = {"graphsmote": {"rf": {"auprc": 0.75, "val_auprc": 0.91}}, "digress": {}}
    rows = pages.augmentation_table(real, aug)
    assert [r["training data"] for r in rows] == ["real only", "+ GraphSMOTE"]
    assert abs(rows[1]["Δ test AUPRC"] - 0.05) < 1e-9 and rows[0]["Δ test AUPRC"] == 0.0


def test_load_augmented_results(tmp_path):
    d = tmp_path / "graphsmote"
    d.mkdir()
    (d / "random_forest.json").write_text(json.dumps({"model_id": "random_forest", "auprc": 0.8}))
    (tmp_path / "empty").mkdir()
    got = pages.load_augmented_results(str(tmp_path))
    assert set(got) == {"graphsmote"} and got["graphsmote"]["random_forest"]["auprc"] == 0.8


def test_wallet_flag_stats():
    import numpy as np

    s = np.array([0.9, 0.6, 0.2, 0.1, 0.7])
    y = np.array([1, 0, 0, -1, 1])
    st = pages.wallet_flag_stats(s, y)
    assert st["flagged"] == 3 and abs(st["flag_rate"] - 0.6) < 1e-9
    assert st["illicit_flag_rate"] == 1.0 and st["licit_flag_rate"] == 0.5


def test_live_stage_rows_ordered_by_campaign():
    rows = pages.live_stage_rows({
        "mule": {"total": 4, "flagged": 4, "illicit": True},
        "ransom_address": {"total": 1, "flagged": 1, "illicit": True},
        "consolidation": {"total": 2, "flagged": 1, "illicit": True},
        "exchange_deposit_receiving_illicit": {"total": 1, "flagged": 0, "illicit": False}})
    assert [r["stage"][0] for r in rows] == ["1", "3", "4", "5"]
    assert rows[2]["caught"] == 0.5 and rows[3]["counts as attacker"] == "no"


def test_manifest_rows():
    rows = pages.manifest_rows({"feeds\\sdn.xml": {"bytes": 2_500_000, "sha256": "abcdef0123456789",
                                                    "fetched_utc": "2026-11-05T04:39:46+00:00"}})
    assert rows == [{"source": "feeds", "file": "sdn.xml", "size (MB)": 2.5,
                     "fetched (UTC)": "2026-11-05 04:39", "sha256": "abcdef012345…"}]


# --------------------------------------------------------------------------- #
# Demo control page (ops agent outputs + request files)
# --------------------------------------------------------------------------- #
_CONTAINERS = "\n".join([
    '{"name": "p-demo-1", "service": "demo", "state": "exited", "status": "Exited (0) 2 minutes ago"}',
    '{"name": "p-monitor-1", "service": "monitor", "state": "running", "status": "Up 5 minutes"}',
    'not json',
    '{"name": "p-bitcoind-1", "service": "bitcoind", "state": "running", "status": "Up 5 minutes (healthy)"}',
])


def test_parse_containers_and_demo_status():
    cs = pages.parse_containers(_CONTAINERS)
    assert [c["service"] for c in cs] == ["demo", "monitor", "bitcoind"]   # bad line skipped
    assert pages.batch_demo_status(cs)[0] == "done"
    assert pages.batch_demo_status([{"service": "demo", "state": "running", "status": "Up"}])[0] \
        == "running"
    assert pages.batch_demo_status([{"service": "demo", "state": "exited",
                                     "status": "Exited (1) 1 minute ago"}])[0] == "failed"
    assert pages.batch_demo_status([])[0] == "not started"


def test_component_rows_heartbeats():
    from datetime import datetime, timezone

    now = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
    rows = pages.component_rows(pages.parse_containers(_CONTAINERS),
                                {"updated": "2026-01-01T11:59:55+00:00", "height": 42},
                                {"updated": "2026-01-01T11:00:00+00:00", "height": 40}, now)
    by = {r["component"]: r for r in rows}
    assert by["Batch demo"]["state"] == "finished"
    assert by["Monitor"]["last activity"] == "block 42 · 5 s ago"
    assert by["Simulator"]["last activity"].endswith("(stale)")
    assert by["Simulator"]["state"] == "not created"
    assert "Block explorer" not in by                        # optional, not created


def test_request_files_and_load_ops(tmp_path):
    ok, err = pages.request_attack(str(tmp_path / "live"))
    assert ok and (tmp_path / "live" / "control" / "attack").exists()
    ok, err = pages.request_reset(str(tmp_path / "ops"))
    assert ok and (tmp_path / "ops" / "request" / "reset").exists()
    (tmp_path / "ops" / "logs").mkdir()
    (tmp_path / "ops" / "logs" / "monitor.log").write_text("line1\nline2\n")
    (tmp_path / "ops" / "containers.jsonl").write_text(_CONTAINERS)
    (tmp_path / "ops" / "agent.json").write_text('{"updated": "2026-01-01T00:00:00+00:00"}')
    got = pages.load_ops(str(tmp_path / "ops"))
    assert len(got["containers"]) == 3 and got["logs"]["monitor"] == "line1\nline2\n"
    assert got["agent"]["updated"].startswith("2026") and got["last_action"] is None


def test_request_reports_unwritable_folder(tmp_path):
    blocker = tmp_path / "file"
    blocker.write_text("x")                                # a FILE where a folder should be
    ok, err = pages.request_reset(str(blocker))
    assert not ok and "start script" in err
