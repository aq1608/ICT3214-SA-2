"""Shared by every dashboard page: artifact loaders, names, glossary, small helpers.

Pure functions wherever possible (no Streamlit call at import time), so the data
layer is unit-tested headless (tests/test_dashboard.py).
"""
from __future__ import annotations

import glob
import json
import os
import re


ARTIFACTS = "artifacts"
REPORTS = f"{ARTIFACTS}/reports"

# readable model names for display (ids stay the artifact file stems)
MODEL_NAMES = {
    "random_forest": "Random Forest",
    "random_forest_tuned": "Random Forest (tuned, recency-weighted)",
    "isolation_forest": "Isolation Forest",
    "graphsage": "GraphSAGE",
    "temporal_gnn": "Temporal GNN",
    "subgraph_contrastive": "Subgraph-contrastive GNN",
    "gcn": "GCN",
    "gat": "GATv2",
    "gcn_rolling": "GCN (sliding window)",
    "gat_rolling": "GATv2 (sliding window)",
}
UNSUPERVISED = {"isolation_forest"}

# session-state key carrying the selected entity across pages
ENTITY_KEY = "selected_entity"

# label -> st.Page, filled in by app.main() so pages can st.page_link each other
NAV: dict = {}


# --------------------------------------------------------------------------- #
# small artifact loaders (pure; no Streamlit)
# --------------------------------------------------------------------------- #
def _load_json(path: str):
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _mtime(path: str) -> float:
    return os.path.getmtime(path) if os.path.exists(path) else 0.0


def _cache(fn):
    """`st.cache_data` when Streamlit is importable, identity otherwise.

    Cached loaders take the file mtime as an argument, so a rewritten artifact
    invalidates its cache entry automatically.
    """
    try:
        import streamlit as st
    except Exception:  # headless tests / no UI extra installed
        return fn
    return st.cache_data(show_spinner=False)(fn)


@_cache
def _load_json_cached(path: str, mtime: float):
    return _load_json(path)


def load(path: str):
    """Cached JSON load keyed on the file's modification time."""
    return _load_json_cached(path, _mtime(path))


def load_results(results_dir: str = f"{ARTIFACTS}/results") -> dict[str, dict]:
    out = {}
    for p in sorted(glob.glob(os.path.join(results_dir, "*.json"))):
        out[os.path.splitext(os.path.basename(p))[0]] = _load_json(p)
    return out


def load_real_baseline() -> dict[str, dict]:
    """Detectors trained on real data only, steps 1-29, no refit (``results_real/``).

    The "real only" reference for the synthetic-augmentation and feature-set
    comparisons, which were run the same way. Empty when it has not been built;
    callers then fall back to ``results/``.
    """
    return load_results(f"{ARTIFACTS}/results_real")


def load_data_report() -> dict | None:
    return load(f"{ARTIFACTS}/data_report.json")


def load_synth_report() -> dict | None:
    return load(f"{ARTIFACTS}/synth/validation_report.json")


def label_counts(dr: dict | None) -> dict:
    """Label counts from a data report (nested under `graph`; legacy top-level)."""
    if not dr:
        return {}
    return (dr.get("graph") or {}).get("label_counts") or dr.get("label_counts") or {}


_REPORT_RE = re.compile(
    r"Forensic report for node (?P<node>\d+)\s*\n"
    r"Verdict: (?P<verdict>\w+) \(risk=(?P<risk>[\d.]+), threshold=(?P<thr>[\d.]+)\)\s*\n"
    r"Actor: (?P<actor>[^\n]*)\n"
    r"ATT&CK: (?P<attack>[^\n]*)\n"
    r"STIX: (?P<stix>[^\n]*)\n"
    r"Fund-flow: (?P<flow>[^\n]*)\n"
    r"Why flagged: (?P<why>[^\n]*)")


def parse_report_md(text: str) -> list[dict]:
    """Fallback: recover structured reports from the narrative `report.md`."""
    starts = [m.start() for m in _MD_HEAD.finditer(text)]
    if starts:  # forensic-report markdown format
        blocks = [text[a:b] for a, b in zip(starts, starts[1:] + [len(text)])]
        return [r for r in (_parse_md_block(b.rstrip().removesuffix("---")) for b in blocks) if r]
    out = []  # legacy plain-text format
    for m in _REPORT_RE.finditer(text):
        actor = m["actor"].strip()
        attack = m["attack"].strip()
        flow = m["flow"].strip()
        paths = [] if flow.startswith("(") else [
            [int(n) for n in p.split("->")] for p in flow.split(";") if p.strip()]
        sub = re.search(r"subgraph \[([\d,\s]*)\]", m["why"])
        fid = re.search(r"fidelity=([\d.]+)", m["why"])
        spa = re.search(r"sparsity=([\d.]+)", m["why"])
        stix = re.search(r"bundle (\S+)", m["stix"])
        out.append({
            "node_id": int(m["node"]),
            "time_step": None,
            "risk_score": float(m["risk"]),
            "threshold": float(m["thr"]),
            "verdict": m["verdict"],
            "actor": None if actor.startswith("UNATTRIBUTED") else actor,
            "attack_techniques": [] if attack.startswith("(") else
            [t.strip() for t in attack.split(",")],
            "wallets": [],
            "stix_bundle_id": stix.group(1) if stix else None,
            "fund_flow_paths": paths,
            "explanation_subgraph": [int(n) for n in sub.group(1).split(",")] if sub and
            sub.group(1).strip() else [],
            "fidelity": float(fid.group(1)) if fid else 0.0,
            "sparsity": float(spa.group(1)) if spa else 0.0,
            "narrative": m.group(0),
        })
    return out


_MD_HEAD = re.compile(r"^# Forensic report - node (\d+)", re.M)


def _parse_md_block(block: str) -> dict | None:
    """One forensic-report markdown file (``# Forensic report - node N`` ...)."""
    head = _MD_HEAD.search(block)
    if not head:
        return None
    verdict = re.search(r"\*\*Verdict: (\w+)\*\* \(risk ([\d.]+), threshold ([\d.]+)\)", block)
    actor = re.search(r"^Actor: \*\*(.+?)\*\*", block, re.M)
    wallets = re.search(r"^Wallets: (.+)$", block, re.M)
    attack = re.search(r"^## MITRE ATT&CK\n(.+)$", block, re.M)
    stix = re.search(r"^Bundle: `([^`]+)`", block, re.M)
    sub = re.search(r"Key subgraph: \d+ node\(s\) \[([\d,\s]*)\]", block)
    fid = re.search(r"Fidelity (\d+(?:\.\d+)?)", block)
    spa = re.search(r"sparsity (\d+(?:\.\d+)?)", block)
    method = re.search(r"^Method: (SubgraphX|GNNExplainer)", block, re.M)
    flow_sec = block.split("## Fund flow", 1)[1].split("##", 1)[0] if "## Fund flow" in block else ""
    paths = [[int(n) for n in re.findall(r"\d+", re.sub(r"\(\d+ hop\(s\)\)", "", ln))]
             for ln in flow_sec.splitlines() if ln.startswith("- ")]
    techs = attack.group(1).strip() if attack else ""
    return {
        "node_id": int(head.group(1)),
        "time_step": None,
        "risk_score": float(verdict.group(2)) if verdict else 0.0,
        "threshold": float(verdict.group(3)) if verdict else None,
        "verdict": verdict.group(1) if verdict else "?",
        "actor": actor.group(1) if actor else None,
        "attack_techniques": [] if not techs or techs.startswith("No technique") else
        [t.strip() for t in techs.split(",")],
        "wallets": re.findall(r"`([^`]+)`", wallets.group(1)) if wallets else [],
        "stix_bundle_id": stix.group(1) if stix else None,
        "fund_flow_paths": paths,
        "explanation_subgraph": [int(n) for n in sub.group(1).split(",")] if sub and
        sub.group(1).strip() else [],
        "fidelity": float(fid.group(1)) if fid else None,
        "sparsity": float(spa.group(1)) if spa else None,
        "explainer": ({"SubgraphX": "SubgraphX", "GNNExplainer": "GNNExplainer baseline"}
                      [method.group(1)] if method else None),
        "narrative": block.strip(),
    }


def load_reports() -> list[dict]:
    """Per-entity forensic reports, most-suspicious first ([] when absent)."""
    data = load(f"{REPORTS}/reports.json")
    if data is None:
        md = f"{REPORTS}/report.md"
        if not os.path.exists(md):
            return []
        with open(md, encoding="utf-8") as fh:
            data = parse_report_md(fh.read())
    return sorted(data, key=lambda r: -float(r.get("risk_score", 0.0)))


def load_summary() -> dict | None:
    s = load(f"{REPORTS}/summary.json")
    if s is None:
        reps = load_reports()
        if not reps:
            return None
        att = sum(1 for r in reps if r.get("actor"))
        s = {"flagged_reports": len(reps), "attributed": att, "unattributed": len(reps) - att}
    return s


def is_cti_linked(report: dict) -> bool:
    """Reported because it touches a CTI-listed wallet, not because it was a top alert."""
    return report.get("selection") == "cti_linked"


def stage_status() -> dict[str, bool]:
    """Which dashboard pages have their input artifacts (sidebar badges)."""
    return {
        "About the project": True,
        "Overview": load_data_report() is not None or bool(load_results()),
        "Model comparison": bool(load_results()),
        "Stream replay": os.path.exists(f"{ARTIFACTS}/stream/replay.json"),
        "Synthetic data": os.path.exists(f"{ARTIFACTS}/synth/validation_report.json"),
        "Entity investigation": bool(load_reports()),
        "Wallets & actors": os.path.exists(f"{ARTIFACTS}/wallets/data_report.json"),
        "Threat feeds": os.path.exists(FEED_TABLE),
        "Live chain": os.path.exists(f"{ARTIFACTS}/live/state.json"),
        "Reproduce": True,
        "Demo control": True,
    }


#: every parsed CTI feed row, written by scripts/build_data.py
FEED_TABLE = f"{ARTIFACTS}/feed_addresses.parquet"


@_cache
def _feed_table_cached(path: str, mtime: float):
    import pandas as pd

    return pd.read_parquet(path)


def load_feed_table(path: str = FEED_TABLE):
    """The CTI feed table as a DataFrame (None when absent or unreadable)."""
    if not os.path.exists(path):
        return None
    try:
        return _feed_table_cached(path, _mtime(path))
    except Exception:  # noqa: BLE001 - a broken parquet must not take the page down
        return None


def load_wallet_result() -> dict | None:
    """The wallet detector's result (AUPRC, validation-tuned threshold, flag rate)."""
    return load(f"{ARTIFACTS}/results_wallets/wallet_graphsage.json")


def load_chain_model() -> dict | None:
    """Training report of the live-chain model (scripts/train_chain_detector.py)."""
    return load(f"{ARTIFACTS}/results_live/chain_model.json")


def money(x) -> str:
    """$1.2M / $34.5k / $120 (or '-' when missing)."""
    if x is None:
        return "-"
    x = float(x)
    for unit, div in (("B", 1e9), ("M", 1e6), ("k", 1e3)):
        if abs(x) >= div:
            return f"${x / div:,.1f}{unit}"
    return f"${x:,.0f}"


def entity_stix_bundle(bundle: dict, wallets: list[str]) -> dict | None:
    """Slice the combined STIX bundle down to the objects for `wallets`."""
    if not bundle or not wallets:
        return None
    objs = bundle.get("objects", [])
    wset = set(wallets)
    # wallet observables (STIX 2.1 `cryptocurrency-wallet`; legacy `-address`)
    keep = {o["id"] for o in objs if o.get("type") in ("cryptocurrency-wallet",
                                                       "cryptocurrency-address")
            and o.get("value") in wset}
    keep |= {o["id"] for o in objs if o.get("type") == "indicator"
             and any(f"'{w}'" in o.get("pattern", "") for w in wset)}
    if not keep:
        return None
    rels = [o for o in objs if o.get("type") == "relationship"]
    # hop 1: relationships touching the wallet/indicator (-> actor identity)
    hop1 = [o for o in rels if o.get("source_ref") in keep or o.get("target_ref") in keep]
    actors = {o.get("source_ref") for o in hop1} | {o.get("target_ref") for o in hop1}
    keep |= {o["id"] for o in hop1} | actors
    # hop 2: what those actors `use` (ATT&CK attack-patterns)
    hop2 = [o for o in rels if o.get("source_ref") in actors
            and o.get("relationship_type") == "uses"]
    keep |= {o["id"] for o in hop2} | {o.get("target_ref") for o in hop2}
    picked = [o for o in objs if o["id"] in keep]
    if not picked:
        return None
    return {"type": "bundle", "id": bundle.get("id"), "objects": picked}


def explanation_dot(entity: int, expl: dict | None, report: dict) -> str:
    """Graphviz DOT for an entity's explanation subgraph + fund-flow paths."""
    if expl:
        nodes = {n["id"]: n.get("label", -1) for n in expl.get("nodes", [])}
        edges = [tuple(e) for e in expl.get("edges", [])]
        paths = expl.get("fund_flow_paths", [])
    else:  # reconstruct from the report alone (no induced edges known)
        nodes = {n: -1 for n in report.get("explanation_subgraph", [])}
        paths = report.get("fund_flow_paths", [])
        edges = []
        for n in (n for p in paths for n in p):
            nodes.setdefault(n, -1)
    nodes.setdefault(entity, 1)
    flow_edges = {(p[i], p[i + 1]) for p in paths for i in range(len(p) - 1)}
    colours = NODE_COLOURS
    lines = ["digraph G {", 'rankdir=LR; bgcolor="transparent";',
             'node [shape=circle style=filled fontcolor=white fontname="Helvetica" '
             'fontsize=10 width=0.6 fixedsize=true];',
             'edge [color="#adbac7" arrowsize=0.6];']
    for n, lab in sorted(nodes.items()):
        extra = ' penwidth=4 color="#f0b72f"' if n == entity else ""
        lines.append(f'"{n}" [fillcolor="{colours.get(lab, "#768390")}"{extra}];')
    for a, b in sorted(set(edges) | flow_edges):
        style = ' color="#f0b72f" penwidth=2.5' if (a, b) in flow_edges else ""
        lines.append(f'"{a}" -> "{b}" [{style.strip()}];' if style else f'"{a}" -> "{b}";')
    lines.append("}")
    return "\n".join(lines)


def _st():
    import streamlit as st
    return st


def _f3(x) -> str:
    """3-dp number, or '-' when missing (explanation not computed)."""
    return "-" if x is None else f"{float(x):.3f}"


def _name(mid: str) -> str:
    if mid.endswith("@demo"):   # curve from scripts/demo.py's own refit
        return _name(mid[:-5]) + " (demo run)"
    return MODEL_NAMES.get(mid, mid.replace("_", " ").title())


#: synthetic-data generator id -> display name
METHOD_NAMES = {"smote": "SMOTE", "graphsmote": "GraphSMOTE", "ctgan": "CTGAN",
                "tvae": "TVAE", "digress": "DiGress"}

#: colour-blind-safe node colours (same palette as the Live chain page)
NODE_COLOURS = {1: "#b42318", 0: "#2e77d0", -1: "#768390"}   # illicit / licit / unknown


def method_name(m: str | None) -> str:
    return METHOD_NAMES.get(str(m).lower(), str(m)) if m else "?"


def pass_mark(b) -> str:
    """Pass/fail cell text: unambiguous where a blank checkbox was not."""
    return "—" if b is None else ("✅ pass" if b else "❌ fail")


def load_coverage() -> dict | None:
    """The attribution coverage (`scripts/run_attribution.py`), if run."""
    return load(f"{REPORTS}/attribution/coverage.json")


def load_curves(results_dir: str = f"{ARTIFACTS}/results") -> dict[str, dict]:
    """Saved PR curves + confusion matrices, model id -> summary."""
    out = {}
    for p in sorted(glob.glob(os.path.join(results_dir, "curves", "*.json"))):
        c = _load_json(p)
        if c and c.get("precision"):
            out[os.path.splitext(os.path.basename(p))[0]] = c
    return out


def staleness_s(updated: str | None, now=None) -> float | None:
    """Seconds since an ISO-8601 timestamp (None when missing / unparsable)."""
    from datetime import datetime, timezone

    if not updated:
        return None
    try:
        ts = datetime.fromisoformat(str(updated).replace("Z", "+00:00"))
    except ValueError:
        return None
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=timezone.utc)
    now = now or datetime.now(timezone.utc)
    return max(0.0, (now - ts).total_seconds())


def _ago(seconds: float) -> str:
    m = int(seconds // 60)
    return (f"{int(seconds)} s" if seconds < 60 else f"{m} min" if m < 120
            else f"{m // 60} h {m % 60} min")


#: Live chain: monitor considered offline after this long without an update
LIVE_STALE_S = 60


# --------------------------------------------------------------------------- #
# plain-language help: glossary, per-page "how to read", data-driven summaries
# --------------------------------------------------------------------------- #
GLOSSARY = {
    "Transaction / address": "On the batch pages (Elliptic dataset) each item is one Bitcoin "
                             "*transaction*. On the Live chain page each item is one Bitcoin "
                             "*address* (an account that sends and receives coins).",
    "Illicit / licit / unknown": "Dataset labels. Illicit = linked to crime (scams, ransomware, "
                                 "dark markets). Licit = legitimate (exchanges, wallets, miners). "
                                 "Unknown = never labelled.",
    "Time step": "Elliptic is cut into 49 snapshots about two weeks apart. Steps 1-29 train the "
                 "models and 30-34 choose between them; the chosen models are then refit on "
                 "1-34 and tested on 35-49, data they have never seen.",
    "Risk score": "A number from 0 to 1 that a detector gives each item. Higher = more suspicious.",
    "Threshold": "The cut-off on the risk score. Anything at or above it becomes an alert.",
    "Alert / flagged": "An item whose risk score crossed the threshold.",
    "Precision": "Of everything flagged, the share that really was illicit. 1.0 = no false alarms.",
    "Recall": "Of everything really illicit, the share that was flagged. 1.0 = nothing missed.",
    "F1": "One number balancing precision and recall. 1.0 is perfect, 0 is useless.",
    "AUPRC": "Area under the precision-recall curve: detector quality over every possible "
             "threshold. 1.0 is perfect; random guessing scores roughly the share of illicit "
             "items (about 0.07 on the test split).",
    "Latency": "How long scoring took. The budget is 2 seconds per batch (or per block).",
    "Stream replay vs Live chain": "Stream replay re-plays the Elliptic test period as if it "
                                   "were arriving live. Live chain is genuinely live: a Bitcoin "
                                   "node on this computer, scored block by block.",
    "CTI feed": "Cyber-threat-intelligence list of addresses already known to belong to "
                "criminals, e.g. Ransomwhere for ransomware payments.",
    "Attribution": "Naming who is behind an address by matching it, or its cluster, to a CTI feed.",
    "MITRE ATT&CK": "Public catalogue of attacker techniques, e.g. T1486 = Data Encrypted for "
                    "Impact (ransomware).",
    "STIX 2.1": "Standard JSON format for sharing threat intelligence between tools.",
    "Fund flow / hop": "Following the money from one item to the next. Each step is one hop.",
    "Peel chain": "Laundering pattern: a large amount is passed along a chain of fresh addresses, "
                  "and each step 'peels' a small part off to the side.",
    "Fan-out / sweep": "Fan-out = one payment split to many addresses (smurfing). Sweep = "
                       "everything moved onward in one go right after it arrives.",
    "Taint / exposure": "How closely an address's money traces back to a CTI-listed address: "
                        "in hops (taint) or as a share of its funds (exposure).",
    "Regtest": "A private Bitcoin network running on this computer. Real Bitcoin software, but "
               "the coins are worthless and blocks are made on demand.",
    "Rules vs trained model": "Two detectors watch the live chain. The rules are hand-written "
                              "laundering patterns plus closeness to a CTI-listed address. The "
                              "trained model is a Random Forest that learned from labelled data "
                              "an earlier simulation generated; it sees behaviour only, never "
                              "the CTI feed.",
    "Feed delay": "Real threat feeds list an address some time after the crime. The live demo "
                  "can withhold its feed entry for a number of blocks to show what is still "
                  "caught in the meantime.",
    "CTI-linked transaction": "A transaction that sends from or pays to an address on a CTI "
                              "feed. Reported on Entity investigation whatever its risk score.",
    "SDN / sanction programme": "OFAC's list of sanctioned people and organisations, and the "
                                "legal programme each is listed under (e.g. CYBER2 = malicious "
                                "cyber activity, DPRK3 = North Korea).",
}

#: live-detector rule id -> plain label (bar chart on the Live chain page)
RULE_LABELS = {
    "listed": "On a CTI feed",
    "exposure": "Money mostly from a listed address",
    "taint": "Downstream of a listed address",
    "peel_chain": "Part of a peel chain",
    "fan_out": "Split to 6+ addresses",
    "sweep": "Swept everything onward",
    "consolidation": "Collected from many, then swept",
    "rapid_pass_through": "Spent within 1 block",
    "anomaly": "Unusual vs normal traffic",
}

#: simulator campaign stage -> what is happening on chain
CAMPAIGN_STAGES = {
    "ransom": "the victim pays the ransom to the attacker's address (the one on the CTI feed)",
    "peel": "the attacker passes the money along fresh addresses, peeling a little off each block",
    "fanout": "the rest is split across many 'mule' addresses to blur the trail",
    "sweep": "the mules send everything to one consolidation address",
    "cashout": "the consolidated coins go to an exchange deposit to be cashed out",
}


def glossary_sidebar() -> None:
    """Sidebar glossary of every term the pages use."""
    st = _st()
    with st.sidebar.expander("Glossary", icon=":material/menu_book:"):
        for term, text in GLOSSARY.items():
            st.markdown(f"**{term}**: {text}")


def _guide(st, how: str, summary: str | None = None) -> None:
    """'In plain words' summary box + a collapsible 'How to read this page'."""
    if summary:
        st.info(summary, icon=":material/lightbulb:")
    with st.expander("How to read this page", icon=":material/help:"):
        st.markdown(how)


def select_winner(results: dict, winner: dict | None = None) -> tuple[str, dict, str] | None:
    """The project's selected detector: never picked on the test set.

    Uses ``checkpoints/winner.json`` (written by train_detect.py, selected on
    validation AUPRC); otherwise the highest *validation* AUPRC in the results;
    test AUPRC only as a last resort, and the returned rule says so.
    Returns (model_id, result, how-it-was-chosen) or None when there are no results.
    """
    if not results:
        return None
    if winner is None:
        winner = load(f"{ARTIFACTS}/checkpoints/winner.json")
    if winner and winner.get("model_id") in results:
        how = str(winner.get("selected_on") or "val_auprc").replace("val_auprc",
                                                                   "validation AUPRC")
        return winner["model_id"], results[winner["model_id"]], f"selected on {how}"
    with_val = {k: v for k, v in results.items() if v.get("val_auprc") is not None}
    if with_val:
        mid = max(with_val, key=lambda k: with_val[k]["val_auprc"])
        return mid, results[mid], "highest validation AUPRC"
    mid = max(results, key=lambda k: results[k].get("auprc", 0.0))
    return mid, results[mid], "highest test AUPRC (no validation scores saved)"


def _best_operating_point(r: dict):
    """(threshold pct, F1, precision, recall) at a result's best-F1 threshold."""
    f1 = r.get("f1") or {}
    if not f1:
        return None
    t = max(f1, key=f1.get)
    return t, f1[t], (r.get("precision") or {}).get(t), (r.get("recall") or {}).get(t)


def _share(x: float | None) -> str:
    """Percentage that never rounds 299/300 up to '100%'; '-' when undefined.

    Recall is None on a fresh live chain until the first attacker address exists,
    while precision may already be set (false alarms on normal traffic)."""
    if x is None:
        return "-"
    return f"{x:.0%}" if x in (0.0, 1.0) or 0.01 <= x <= 0.99 else f"{x:.1%}"
def _page_ref(label: str):
    """st.Page object registered by app.main() under `label` (for st.page_link)."""
    return NAV.get(label)


# --------------------------------------------------------------------------- #
# where each family of artifacts lives
# --------------------------------------------------------------------------- #
WALLETS = f"{ARTIFACTS}/wallets"   # the Elliptic++ wallet graph
LIVE = f"{ARTIFACTS}/live"         # written by the live monitor + simulator (bfp.chain)
OPS = f"{ARTIFACTS}/ops"           # written by the ops agent; buttons drop request files here
