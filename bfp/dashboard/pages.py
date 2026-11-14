"""Dashboard page render functions (Member 6).

Every page reads PRECOMPUTED artifacts only (never trains or scores live):

* `artifacts/data_report.json`                 dataset stats
* `artifacts/results/*.json`                   detector metrics
* `artifacts/reports/{summary,reports,explanation}.json`, `report.md`, `stix.json`
                                               Member 5 / demo outputs
* `artifacts/stream/replay.json`               streaming replay (demo)
* `artifacts/synth/validation_report.json`     synthetic-data quality

Pages whose inputs are absent render an explicit "stage unavailable" message
(Requirement 12.2) instead of failing.

These functions are import-side-effect free: Streamlit calls happen only when a
page function runs, so the module imports cleanly without a running server.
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
    "isolation_forest": "Isolation Forest",
    "graphsage": "GraphSAGE",
    "temporal_gnn": "Temporal GNN",
    "subgraph_contrastive": "Subgraph-contrastive GNN",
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
    if starts:  # Member 5 markdown format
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
    """One Member-5 markdown report (``# Forensic report - node N`` ...)."""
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


def stage_status() -> dict[str, bool]:
    """Which dashboard pages have their input artifacts (sidebar badges)."""
    has_reports = bool(load_reports())
    return {
        "Overview": load_data_report() is not None or bool(load_results()),
        "Model comparison": bool(load_results()),
        "Live stream": os.path.exists(f"{ARTIFACTS}/stream/replay.json"),
        "Entity investigation": has_reports,
        "Fund-flow / explanation": has_reports,
        "Synthetic-data validation": os.path.exists(f"{ARTIFACTS}/synth/validation_report.json"),
        "Downloads": has_reports or os.path.exists(f"{REPORTS}/stix.json"),
        "Live chain": os.path.exists(f"{ARTIFACTS}/live/state.json"),
        "Wallets": os.path.exists(f"{ARTIFACTS}/wallets/data_report.json"),
        "Reproduce": True,
        "Demo control": True,
    }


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
    """Member 5's attribution coverage (`scripts/run_attribution.py`), if run."""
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
                 "models, 30-34 tune them, 35-49 test them on data they have never seen.",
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


def overview_summary(dr: dict | None, results: dict, summary: dict | None) -> str | None:
    parts = []
    lc = label_counts(dr)
    if lc:
        total = sum(int(v) for v in lc.values())
        parts.append(f"The dataset holds **{total:,} Bitcoin transactions**: "
                     f"{lc.get('illicit', 0):,} labelled illicit, {lc.get('licit', 0):,} licit "
                     f"and {lc.get('unknown', 0):,} never labelled.")
    if results:
        bid, best, _ = select_winner(results)
        op = _best_operating_point(best)
        if op and op[2] is not None and op[3] is not None:
            t, _, p, r = op
            parts.append(f"The selected detector, **{_name(bid)}** (chosen on validation data, "
                         f"never on the test set), was tested on later transactions "
                         f"it never saw. Flagging its top {100 - float(t):g}% most suspicious "
                         f"transactions, it catches **{r:.0%} of the illicit ones**, and "
                         f"**{p:.0%} of its alerts are correct**.")
    if summary:
        parts.append(f"{summary.get('flagged_reports', 0)} flagged transactions got a full "
                     f"forensic report; {summary.get('attributed', 0)} of them matched a known "
                     "criminal group on a threat-intelligence feed.")
        cov = load_coverage()
        if cov and not summary.get("attributed"):
            parts.append(f"That is expected: only {cov.get('feed_wallets_in_graph', 0)} "
                         "feed-listed wallets appear anywhere in this dataset (details on "
                         "Entity investigation).")
    return " ".join(parts) or None


def _share(x: float) -> str:
    """Percentage that never rounds 299/300 up to '100%'."""
    return f"{x:.0%}" if x in (0.0, 1.0) or 0.01 <= x <= 0.99 else f"{x:.1%}"


def live_summary(state: dict) -> str | None:
    m = state.get("metrics") or {}
    if state.get("height") is None:
        return None
    s = (f"The local Bitcoin network is at block **{state['height']}**. The monitor has seen "
         f"{state.get('addresses', 0):,} addresses in {state.get('transactions', 0):,} "
         f"transactions and raised **{state.get('alerts', 0)} alerts**.")
    if m.get("precision") is not None:
        s += (f" Because the attack is simulated we know the right answer: "
              f"{m.get('true_positives', 0)} alerts are real attacker addresses and "
              f"{m.get('false_positives', 0)} are false alarms (precision "
              f"**{_share(m['precision'])}**), and it has caught {m.get('true_positives', 0)} of "
              f"the {m.get('illicit_addresses_on_chain', 0)} attacker addresses so far "
              f"(recall **{_share(m['recall'])}**).")
    d = m.get("mean_blocks_to_detect")
    if d is not None:
        s += (" Attacker addresses are usually flagged **in the same block** they first appear"
              if d < 0.5 else f" On average an attacker address is flagged {d:g} blocks after it "
              "first appears") + f" (mean delay {d:g} blocks)."
    return s


HOW_OVERVIEW = """
**Top row: the dataset.** How many transactions carry each label. *Illicit : licit* shows how
rare crime is (e.g. 1:10 = one illicit for every ten licit). Because crime is rare, plain accuracy
is misleading (a model that says "licit" every time would be over 90% accurate and useless), so
the pipeline reports precision, recall, F1 and AUPRC instead (see the Glossary in the sidebar).

**Second row: the results.**
- **Test AUPRC**: overall quality of the selected detector on the unseen test period, 0 to 1,
  higher is better. The detector is chosen on the *validation* period, never on the test set.
- **Best illicit F1**: the same detector's best balance of catching crime vs avoiding false alarms.
- **Flagged entities**: how many flagged transactions got a full forensic report.
- **Attributed / unattributed**: of those, how many were matched to a named group on a threat feed.

**Bar chart.** Each bar is one time step (a two-week snapshot); its height is the number of
illicit transactions in it. Models learn from the early steps and are tested on the later ones.
The drop near the end follows a dark-market shutdown around step 43, which makes the test harder.
"""

HOW_MODELS = """
**What is compared.** Five detectors, all trained on time steps 1-29, compared on the validation
steps 30-34 (that is how the ★ selected detector is chosen) and then reported on the test steps
35-49. Choosing on the test set would make the test score look better than it really is.

**Bar chart.** Blue = AUPRC (quality over every threshold), orange = best F1 (quality at the
single best threshold). Longer bars are better; 1.0 is perfect. Dashed lines are the F1 scores
published in the original Elliptic paper (Weber et al. 2019), so you can check our models against
published work.

**Table.**
- *at threshold pct*: where the cut-off sits. 95 means "flag the top 5% of scores".
- *Precision*: of the flagged transactions, the share that really were illicit.
- *Recall*: of all illicit transactions, the share that were flagged.
- *Throughput / Latency*: speed: transactions scored per second, and time per transaction.

Isolation Forest never sees labels (it only looks for "unusual"), so a low score is expected; it is
a baseline.

**Line chart.** What happens as the cut-off moves. Further right = fewer transactions flagged:
precision usually rises (fewer false alarms) while recall falls (more crime missed). Switch
between F1, Precision and Recall with the buttons.

**Precision-recall curves.** The same trade-off over every possible cut-off; the area under each
line is its AUPRC. **Confusion matrix**: at the operating threshold, how many illicit transactions
were caught or missed, and how many licit ones were wrongly flagged.
"""

HOW_STREAM = """
The test period is replayed **as if it were arriving live**, one time step (batch) at a time.
Each new batch is scored together with the few steps before it (the *window*), so links to recent
transactions count.

- **Mean / max batch latency**: how long scoring one batch took. The budget is 2,000 ms; if a batch
  goes over, the pipeline switches to *degraded mode* and batches less often.
- **Throughput**: transactions scored per second.
- **Alerts raised**: transactions whose risk score reached the threshold.

**Alerts per time step**: how many alerts each batch produced. **Batch latency**: time per batch;
a flat line far below 2,000 ms means the pipeline keeps up comfortably. **Detection quality per
time step**: precision, recall and F1 of each batch's alerts against the test labels; the dashed
line marks the dark-market shutdown at step 43.
"""

HOW_ENTITY = """
Click a flagged transaction in the table (riskiest first; click a column header to sort). The
page follows it through the whole pipeline: **detect → attribute → explain**.

- **Risk score**: the detector's suspicion, 0 to 1. **Verdict**: ILLICIT once it is flagged.
- **Time step**: which two-week snapshot it belongs to.
- **Explanation fidelity**: how well the small explanation graph (next page) reproduces the score
  on its own. Close to 1 = the explanation is trustworthy.
- **Why the detector flagged it**: the input features that pushed its score up (red) or down
  (blue) the most.
- **Attribution**: green = matched to a named group through a threat feed; blue = no match, so it
  is only grouped with wallets that behave alike. *Why are so few entities attributed?* shows how
  rarely feed-listed wallets appear in this dataset at all.
- **MITRE ATT&CK**: attacker techniques linked to that group.
- **STIX bundle**: ID of the shareable threat-intel record made for it (see Downloads).
- **Fund flow**: transaction IDs linking it to known-illicit or feed-listed transactions, read left
  to right as money moving. Empty = no such link within the hop limit.
"""

HOW_FLOW = """
This picture answers **"why did the model flag this transaction?"**

- Each circle is a transaction (labelled with its ID): red = known illicit, blue = known licit,
  grey = never labelled. The gold-ringed circle is the one you picked.
- Arrows are money moving between transactions; gold arrows are a traced fund-flow path.
- The explainer (SubgraphX) searched the neighbourhood for the **smallest group of transactions
  that still produces the same score**. That group is what is drawn.
- **Fidelity**: if the model saw only this group, how much of the original score is kept.
  Close to 1 = the drawing captures the real reason.
- **Sparsity**: how much of the neighbourhood was cut away. Higher = smaller, more focused.
- **Subgraph nodes**: how many transactions are in the explanation.
"""

HOW_SYNTH = """
**Why this page exists.** Illicit transactions are rare, so the team tried generators that create
fake ("synthetic") illicit examples to give the detectors more to learn from. This page checks
whether the fakes look real, and whether they actually help.

**Generator comparison** (one row per generator):
- *C2ST AUC*: a classifier tries to tell real from fake. 0.5 = it cannot (good); 1.0 = the fakes
  are obvious.
- *MMD*, *W1*: two distances between real and fake feature distributions. Lower is better; ✅ pass
  means it is under the pass threshold, ❌ fail means it is over.
- *Degree / Clustering pass*: for generators that also create links, whether the fake graph has a
  realistic shape. — = the generator only makes rows, no links, so there is nothing to check.
- *Δ val AUPRC*: change in detector quality when the fakes are added to training. Positive = it
  helped, negative = it hurt.
- *Synthetic edges / Fit (s)*: fake links created, and training time.

**Subgraph quality** (DiGress, which creates whole small graphs): validity = well formed,
uniqueness = not duplicates of each other, novelty = not copies of real ones, typology match =
shaped like a known laundering pattern. The bars count subgraphs per pattern.

**Distribution plots**: real vs fake feature distributions overlaid; closer shapes are better.
"""

HOW_DOWNLOADS = """
- **Combined STIX 2.1 bundle**: every flagged wallet in the standard threat-intel format that
  platforms such as OpenCTI or MISP can import.
- **Forensic reports**: human-readable (Markdown) and machine-readable (JSON) write-ups for every
  flagged transaction.
- **Run summary**: which detector, random seed and data version produced these results, so the
  run can be reproduced.
- **Single entity**: the report and STIX objects for one transaction only.
"""

HOW_LIVE = """
A real Bitcoin node runs on this computer on a private test network (*regtest*). A simulator makes
ordinary payments every few seconds and, when asked, runs a **simulated ransomware laundering
campaign**. The monitor reads every new block, scores every address, and this page shows its output.

**Top row.**
- **Block height**: how many blocks the chain has (it grows by one every few seconds).
- **Addresses / Transactions**: how much activity the monitor has seen so far.
- **Alerts**: addresses whose risk score reached the threshold (0.5).
- **Precision** (recall shown underneath): checked against the simulator's answer key. Precision =
  share of alerts that really are attacker addresses; recall = share of attacker addresses caught.
- **Block latency**: time to read and score one block. The budget is 2,000 ms.

**Red banner**: a campaign is running; it names the current stage and what it means.

**Alerts table**: one row per flagged address. *risk* = score 0 to 1; *attribution* = criminal
group named by the CTI feed ("linked to … (fund flow)" = not on the feed itself, but its money
traces back to that group); *link to CTI* = how many hops the money is from the listed ransom
address; *ATT&CK* = attacker techniques; *ground truth* = the address's real role in the simulated
attack (only knowable because it is simulated); *alert @ block* = when it was first flagged.

**Chain activity**: the simulator's latest transactions. Red dots = part of the attack, grey =
normal traffic. Click *tx* to open it in the block explorer.

**Investigate an alert**: pick an address. The bar chart shows **why** it was flagged: every
address starts at -2.6 and each matching rule adds its bar. Once the bars add up to more than 2.6,
the risk score passes 0.5 and the address is flagged. Longer bar = stronger reason.

**Fund-flow graph**: dark red = on the CTI feed, orange = flagged (with its risk), grey = other.
Arrows are payments labelled in BTC; "N hop(s)" = distance from the listed address; the blue
border is the alert you picked.

**Per-block monitoring**: new alerts per block, and how long each block took to process.
"""


def _entity_picker(st, reports: list[dict], key: str) -> dict:
    """Entity selectbox whose choice persists across pages via session state."""
    ids = [r["node_id"] for r in reports]
    qp = st.query_params.get("entity")
    if qp and qp.isdigit() and int(qp) in ids and ENTITY_KEY not in st.session_state:
        st.session_state[ENTITY_KEY] = int(qp)
    cur = st.session_state.get(ENTITY_KEY, ids[0])
    idx = ids.index(cur) if cur in ids else 0
    by_id = {r["node_id"]: r for r in reports}

    def _fmt(n):
        r = by_id[n]
        who = r.get("actor") or "unattributed"
        return f"node {n}  ·  risk {r['risk_score']:.3f}  ·  {who}"

    choice = st.selectbox("Flagged entity", ids, index=idx, format_func=_fmt, key=key)
    st.session_state[ENTITY_KEY] = choice
    st.query_params["entity"] = str(choice)
    return by_id[choice]


# --------------------------------------------------------------------------- #
# pages
# --------------------------------------------------------------------------- #
def overview() -> None:
    """KPIs: dataset label counts, best model, flagged entities (Requirement 12.1)."""
    st = _st()
    st.header("Overview")
    dr = load_data_report()
    results = load_results()
    summary = load_summary()
    if dr is None and not results:
        st.info("No artifacts found yet. Run `scripts/build_data.py` and "
                "`scripts/train_detect.py` first.")
        return
    _guide(st, HOW_OVERVIEW, overview_summary(dr, results, summary))

    if dr:
        g = dr.get("graph") or {}
        st.caption(f"Dataset **{dr.get('dataset', '?')}** · fingerprint "
                   f"`{str(dr.get('fingerprint', '?'))[:16]}` · "
                   f"{g.get('num_nodes', '?'):,} nodes · {g.get('num_edges', '?'):,} edges"
                   if isinstance(g.get("num_nodes"), int) else
                   f"Dataset **{dr.get('dataset', '?')}**")
        lc = label_counts(dr)
        imb = (g.get("class_imbalance") or {}).get("illicit_to_licit", "-")
        c = st.columns(4)
        c[0].metric("Illicit transactions", f"{lc['illicit']:,}" if "illicit" in lc else "-",
                    help="Labelled as linked to crime (scams, ransomware, dark markets).")
        c[1].metric("Licit transactions", f"{lc['licit']:,}" if "licit" in lc else "-",
                    help="Labelled as legitimate (exchanges, wallets, miners).")
        c[2].metric("Unlabelled transactions", f"{lc['unknown']:,}" if "unknown" in lc else "-",
                    help="Never labelled, so they cannot be used to train or grade the detectors.")
        c[3].metric("Illicit : licit", imb,
                    help="How rare crime is: one illicit transaction for every N licit ones.")

    c = st.columns(4)
    if results:
        best_id, best, how = select_winner(results)
        c[0].metric(f"Test AUPRC · {_name(best_id)}", f"{best.get('auprc', 0):.4f}",
                    help=f"Selected detector ({how}). Overall detection quality across every "
                         "threshold on unseen test data. 1.0 is perfect; random guessing scores "
                         "about the illicit share (~0.07).")
        f1 = best.get("f1") or {}
        c[1].metric("Best illicit F1", f"{max(f1.values()):.4f}" if f1 else "-",
                    help="Best balance of catching illicit transactions (recall) and avoiding "
                         f"false alarms (precision), 0 to 1. Detectors compared: {len(results)}.")
    if summary:
        c[2].metric("Flagged entities", summary.get("flagged_reports", "-"),
                    help="Flagged transactions that received a full forensic report.")
        c[3].metric("Attributed / unattributed",
                    f"{summary.get('attributed', 0)} / {summary.get('unattributed', 0)}",
                    help="Matched to a named criminal group on a threat-intelligence feed / "
                         "not matched (grouped by behaviour only).")

    if dr and dr.get("per_time_step"):
        import pandas as pd

        st.subheader("Illicit transactions per time step")
        df = pd.DataFrame(dr["per_time_step"]).set_index("time_step")
        st.bar_chart(df[["illicit"]], color="#e5534b", height=260,
                     x_label="Time step (two-week snapshot)", y_label="Illicit transactions")
        split = (dr.get("split") or {}).get("rule")
        if split:
            st.caption(f"Split rule: {split}. Models learn from the earlier steps and are "
                       "graded on the later ones, like predicting the future.")


def model_comparison() -> None:
    """Measured vs published AUPRC / F1 across detectors (Requirement 5.3)."""
    st = _st()
    st.header("Model comparison")
    results = load_results()
    if not results:
        st.warning("Stage unavailable: no detector results in `artifacts/results/`. "
                   "Run `scripts/train_detect.py`.")
        return
    import altair as alt
    import pandas as pd

    bid, best, how = select_winner(results)
    op = _best_operating_point(best)
    pub = next((r.get("published") for r in results.values() if r.get("published")), {}) or {}
    msg = (f"**{_name(bid)}** is the selected detector ({how}; validation AUPRC "
           f"{best.get('val_auprc') if best.get('val_auprc') is not None else float('nan'):.2f}, "
           f"test AUPRC {best.get('auprc', 0):.2f}).")
    if op:
        msg += f" Its best F1 is {op[1]:.2f}"
        ref = pub.get("random_forest_f1")
        if bid == "random_forest" and ref:
            near = abs(op[1] - ref) <= 0.05
            msg += (f", {'close to' if near else 'compared with'} the {ref:.2f} published for "
                    "the same method in the original Elliptic paper"
                    + (", so the result is in line with published work" if near else ""))
        msg += "."
    _guide(st, HOW_MODELS, msg)

    rows, curves, published = [], [], {}
    for mid, r in results.items():
        f1 = r.get("f1") or {}
        best_thr = max(f1, key=f1.get) if f1 else None
        prec = (r.get("precision") or {}).get(best_thr)
        rec = (r.get("recall") or {}).get(best_thr)
        published = published or (r.get("published") or {})
        rows.append({
            "Model": _name(mid) + (" (unsupervised)" if mid in UNSUPERVISED else "")
                     + (" ★ selected" if mid == bid else ""),
            "Val AUPRC": r.get("val_auprc"),
            "AUPRC": r.get("auprc", 0.0),
            "Threshold": r.get("threshold"),
            "Best illicit F1": f1.get(best_thr, 0.0) if best_thr else 0.0,
            "at threshold pct": float(best_thr) if best_thr else None,
            "Precision": prec, "Recall": rec,
            "Throughput (nodes/s)": r.get("throughput_rps"),
            "Latency (µs/node)": (r.get("latency_s") or 0) * 1e6,
        })
        for t in f1:
            curves.append({"Model": _name(mid), "threshold pct": float(t),
                           "Precision": (r.get("precision") or {}).get(t),
                           "Recall": (r.get("recall") or {}).get(t), "F1": f1[t]})
    df = pd.DataFrame(rows).sort_values(["Val AUPRC", "AUPRC"], ascending=False,
                                        na_position="last")

    long = df.melt(id_vars="Model", value_vars=["AUPRC", "Best illicit F1"],
                   var_name="Metric", value_name="Score")
    bars = alt.Chart(long).mark_bar().encode(
        y=alt.Y("Model:N", sort=list(df["Model"]), title=None,
                axis=alt.Axis(labelLimit=260)),
        x=alt.X("Score:Q", scale=alt.Scale(domain=[0, 1]), title="Score"),
        yOffset="Metric:N",
        color=alt.Color("Metric:N", scale=alt.Scale(range=["#539bf5", "#e0823d"])),
        tooltip=["Model", "Metric", alt.Tooltip("Score:Q", format=".4f")])
    refs = pd.DataFrame([{"ref": "Weber RF F1", "x": published.get("random_forest_f1")},
                         {"ref": "Weber GCN F1", "x": published.get("gcn_f1")}]).dropna()
    rules = alt.Chart(refs).mark_rule(strokeDash=[4, 4], color="#adbac7").encode(
        x="x:Q", tooltip=["ref", alt.Tooltip("x:Q", format=".3f")])
    labels = rules.mark_text(align="left", dx=4, dy=-6, color="#adbac7").encode(
        text="ref", y=alt.value(0))
    st.altair_chart((bars + rules + labels).properties(height=60 * len(df)),
                    use_container_width=True)
    if published.get("source"):
        st.caption(f"Dashed lines: published {published['source']}. AUPRC is the "
                   "primary metric; F1 is the like-for-like comparison.")

    st.dataframe(df.rename(columns={"AUPRC": "Test AUPRC"}), hide_index=True,
                 use_container_width=True, column_config={
        "Val AUPRC": st.column_config.NumberColumn(
            format="%.4f", help="Validation period (steps 30-34): used to choose the detector"),
        "Test AUPRC": st.column_config.NumberColumn(
            format="%.4f", help="Test period (steps 35-49): reported only, never used to choose"),
        "Threshold": st.column_config.NumberColumn(
            format="%.2f", help="The detector's own operating threshold on the risk score"),
        "Best illicit F1": st.column_config.NumberColumn(format="%.4f"),
        "at threshold pct": st.column_config.NumberColumn(
            format="%.0f", help="Where the cut-off sits: 95 = flag the top 5% of risk scores"),
        "Precision": st.column_config.NumberColumn(
            format="%.3f", help="Share of flagged transactions that really were illicit"),
        "Recall": st.column_config.NumberColumn(
            format="%.3f", help="Share of illicit transactions that were flagged"),
        "Throughput (nodes/s)": st.column_config.NumberColumn(
            format="%.0f", help="Transactions scored per second"),
        "Latency (µs/node)": st.column_config.NumberColumn(
            format="%.2f", help="Microseconds to score one transaction"),
    })
    if any(m in results for m in UNSUPERVISED):
        st.caption("Isolation Forest is an unsupervised anomaly baseline (no labels "
                   "used in training), so its low AUPRC is expected.")

    if curves:
        st.subheader("Precision / recall vs threshold")
        cdf = pd.DataFrame(curves).melt(id_vars=["Model", "threshold pct"],
                                        var_name="Metric", value_name="Score")
        metric = st.segmented_control("Metric", ["F1", "Precision", "Recall"],
                                      default="F1", key="pr_metric") or "F1"
        line = alt.Chart(cdf[cdf["Metric"] == metric]).mark_line(point=True).encode(
            x=alt.X("threshold pct:Q", title="Threshold (score percentile)",
                    scale=alt.Scale(zero=False)),
            y=alt.Y("Score:Q", scale=alt.Scale(domain=[0, 1]), title=metric),
            color="Model:N",
            tooltip=["Model", "threshold pct", alt.Tooltip("Score:Q", format=".3f")])
        st.altair_chart(line.properties(height=300), use_container_width=True)
        st.caption("Further right = a stricter cut-off (fewer transactions flagged): precision "
                   "usually rises and recall falls. F1 peaks where the two are best balanced.")

    curves = load_curves()
    st.subheader("Precision-recall curves")
    if not curves:
        st.caption("No saved curves yet. `scripts/demo.py` writes one for the demo detector and "
                   "`scripts/train_detect.py` writes one per model to `artifacts/results/curves/`.")
        return
    cpts = pd.DataFrame([{"Model": _name(mid), "Recall": r, "Precision": p}
                         for mid, c in curves.items()
                         for p, r in zip(c["precision"], c["recall"])])
    base = float(next(iter(curves.values()))["positives"]) / max(
        1, next(iter(curves.values()))["n"])
    pr = alt.Chart(cpts).mark_line().encode(
        x=alt.X("Recall:Q", scale=alt.Scale(domain=[0, 1])),
        y=alt.Y("Precision:Q", scale=alt.Scale(domain=[0, 1])),
        color="Model:N", tooltip=["Model", alt.Tooltip("Recall:Q", format=".3f"),
                                  alt.Tooltip("Precision:Q", format=".3f")])
    chance = alt.Chart(pd.DataFrame({"Precision": [base]})).mark_rule(
        strokeDash=[4, 4], color="#adbac7").encode(y="Precision:Q")
    st.altair_chart((pr + chance).properties(height=320), use_container_width=True)
    missing = [_name(m) for m in results if m not in curves]
    st.caption("Every possible cut-off at once: up and to the right is better, and the area "
               f"under each line is its AUPRC. Dashed line = random guessing ({base:.1%} of test "
               "transactions are illicit)."
               + (f" Not yet saved for: {', '.join(missing)} (re-run `scripts/train_detect.py`)."
                  if missing else ""))

    pick = st.selectbox("Confusion matrix for", list(curves), format_func=_name, key="cm_pick")
    cm = curves[pick]["confusion"]
    st.markdown(f"At the operating threshold **{curves[pick]['threshold']:.2f}** on "
                f"{curves[pick]['n']:,} labelled test transactions:")
    st.table(pd.DataFrame(
        {"Predicted illicit": [f"{cm['tp']:,} caught", f"{cm['fp']:,} false alarms"],
         "Predicted licit": [f"{cm['fn']:,} missed", f"{cm['tn']:,} correctly cleared"]},
        index=["Actually illicit", "Actually licit"]))


def live_stream() -> None:
    """Streaming replay readouts (Requirements 11.6, 11.7)."""
    st = _st()
    st.header("Live-stream replay")
    data = load(f"{ARTIFACTS}/stream/replay.json")
    if data is None:
        st.warning("Stage unavailable: no streaming replay at "
                   "`artifacts/stream/replay.json` yet. Run `scripts/demo.py`.")
        return
    import pandas as pd

    budget = data.get("latency_budget_ms", 2000)
    mx = data.get("max_latency_ms", 0) or 0
    _guide(st, HOW_STREAM,
           f"The test period ({data.get('events', 0):,} transactions) was replayed as if it were "
           f"arriving live. The detector raised **{data.get('total_alerts', 0):,} alerts**. Each "
           f"batch took {data.get('mean_latency_ms', 0):.0f} ms on average (slowest {mx:.0f} ms), "
           + (f"**well within the {budget:,} ms budget**." if mx <= budget else
              f"**over the {budget:,} ms budget** at times (see the warning below)."))

    c = st.columns(4)
    c[0].metric("Mean batch latency (ms)", f"{data.get('mean_latency_ms', 0):.2f}",
                help=f"Average time to score one batch (one time step). Budget: {budget} ms.")
    c[1].metric("Max batch latency (ms)", f"{mx:.2f}", help="The slowest batch.")
    c[2].metric("Throughput (events/s)", f"{data.get('throughput', 0):,.0f}",
                help="Transactions scored per second.")
    c[3].metric("Alerts raised", f"{data.get('total_alerts', 0):,}",
                help=f"Transactions with a risk score of {data.get('threshold', 0.5):.2f} or more.")
    st.caption(f"Replay of the test split through a {data.get('window_size', '?')}-step "
               f"sliding window · {data.get('events', 0):,} events.")

    per = data.get("per_step")
    if per:
        df = pd.DataFrame(per).set_index("time_step")
        st.subheader("Alerts per time step")
        st.bar_chart(df[["alerts"]], color="#e5534b", height=240,
                     x_label="Time step (batch)", y_label="Alerts")
        st.caption("How many transactions each batch flagged as suspicious.")
        st.subheader("Batch latency (ms)")
        st.line_chart(df[["latency_ms"]], height=200, x_label="Time step (batch)",
                      y_label="Milliseconds")
        st.caption(f"Time to score each batch. Anything under {budget:,} ms keeps up with the "
                   "incoming data.")
        if df["degraded"].any():
            st.warning(f"Degraded mode at steps {list(df.index[df['degraded']])}: "
                       "latency budget exceeded, batching interval widened.")
        if "recall" in df.columns:
            import altair as alt

            st.subheader("Detection quality per time step")
            q = (df[["precision", "recall", "f1"]].rename(
                columns={"precision": "Precision", "recall": "Recall", "f1": "F1"})
                .reset_index().melt(id_vars="time_step", var_name="Metric", value_name="Score")
                .dropna())
            lines = alt.Chart(q).mark_line(point=True).encode(
                x=alt.X("time_step:O", title="Time step (batch)"),
                y=alt.Y("Score:Q", scale=alt.Scale(domain=[0, 1])),
                color=alt.Color("Metric:N", scale=alt.Scale(
                    domain=["Precision", "Recall", "F1"],
                    range=["#539bf5", "#e0823d", "#adbac7"])),
                tooltip=["time_step", "Metric", alt.Tooltip("Score:Q", format=".2f")])
            layers = lines
            if 43 in df.index:
                mark = pd.DataFrame({"time_step": [43], "label": ["dark-market shutdown"]})
                rule = alt.Chart(mark).mark_rule(strokeDash=[4, 4], color="#e5534b").encode(
                    x="time_step:O")
                txt = rule.mark_text(align="left", dx=4, color="#e5534b").encode(
                    text="label", y=alt.value(8))
                layers = lines + rule + txt
            st.altair_chart(layers.properties(height=280), use_container_width=True)
            before = df.loc[df.index < 43]
            after = df.loc[df.index >= 43]
            caught_b = before["true_positives"].sum() / max(1, before["illicit"].sum())
            caught_a = after["true_positives"].sum() / max(1, after["illicit"].sum())
            st.caption(
                f"Checked against the test labels. Before step 43 the detector caught "
                f"**{caught_b:.0%}** of illicit transactions; from step 43 on, after a large dark "
                f"market shut down and criminals changed behaviour, it caught **{caught_a:.0%}**. "
                "This is the known weakness of models trained on older data (Weber et al. 2019).")
    else:
        st.line_chart(data.get("alerts_per_step", []))


def entity_investigation() -> None:
    """Score -> attribution -> ATT&CK -> STIX -> report for a selected entity
    (Requirements 12.1, 12.2). Missing stages are flagged, upstream still shown."""
    st = _st()
    st.header("Entity investigation")
    if not load_results():
        st.warning("Stage unavailable: no detections yet. Run `scripts/train_detect.py`.")
        return
    reports = load_reports()
    if not reports:
        st.info("Detection results exist, but no forensic reports yet. "
                "Run `scripts/demo.py` to attribute and explain flagged entities.")
        return

    summary = load_summary() or {}
    _guide(st, HOW_ENTITY)
    filt = st.segmented_control(
        "Show", ["All", "Attributed", "Unattributed"], default="All", key="ent_filter") or "All"
    shown = [r for r in reports if filt == "All"
             or (filt == "Attributed") == bool(r.get("actor"))]
    st.caption(f"{summary.get('flagged_reports', len(reports))} flagged by "
               f"{_name(summary.get('detector', '?'))} · sorted by risk score")
    if not shown:
        st.info(f"No {filt.lower()} entities.")
        return
    r = _entity_table(st, shown)
    paths = r.get("fund_flow_paths") or []
    st.markdown(
        f"**In plain words:** transaction `{r['node_id']}` scored **{r['risk_score']:.2f}** out of "
        f"1, so it is flagged **{r['verdict']}**. "
        + (f"It was matched to **{r['actor']}** on a threat feed. " if r.get("actor") else
           "No threat feed lists it, so nobody can be named yet. ")
        + (f"Money links it to known-illicit activity through {len(paths)} traced path(s)."
           if paths else "No money trail to known-illicit activity was found within the hop limit."))

    c = st.columns(4)
    c[0].metric("Risk score", f"{r['risk_score']:.3f}",
                help="Detector's suspicion, 0 to 1. Higher = more suspicious.")
    c[1].metric("Verdict", r["verdict"], help="ILLICIT = the risk score reached the threshold.")
    c[2].metric("Time step", r.get("time_step") if r.get("time_step") is not None else "-",
                help="Which two-week snapshot of the dataset it belongs to.")
    c[3].metric("Explanation fidelity", _f3(r.get("fidelity")),
                help="How well the explanation graph alone reproduces the score; close to 1 = "
                     f"trustworthy. Explainer: {r.get('explainer') or 'unknown'}")

    _feature_reasons(st, r)

    st.subheader("Attribution")
    if r.get("actor"):
        st.success(f"Actor: **{r['actor']}**")
    else:
        st.info("Unattributed: no threat-feed match; clustered by behaviour only.")
    _coverage_panel(st, summary)
    techs = r.get("attack_techniques") or []
    st.markdown("**MITRE ATT&CK:** " + (", ".join(f"`{t}`" for t in techs) if techs
                                         else "_none mapped_"))
    if r.get("wallets_in") or r.get("wallets_out"):
        if r.get("wallets_in"):
            st.markdown("**Sent from:** " + _addr_list(r["wallets_in"]))
        if r.get("wallets_out"):
            st.markdown("**Paid to:** " + _addr_list(r["wallets_out"]))
    elif r.get("wallets"):
        st.markdown("**Wallets:** " + _addr_list(r["wallets"]))
    if r.get("cluster_size", 0) > 1:
        st.markdown(f"**Behavioural cluster:** {r['cluster_size']} wallets "
                    f"({r.get('actor') or 'unattributed cluster'})")
    st.markdown(f"**STIX bundle:** `{r.get('stix_bundle_id') or 'unavailable'}`")

    st.subheader("Fund flow")
    if paths:
        st.caption("Each line is a chain of transaction IDs; money moves left to right.")
        for p in paths:
            st.markdown(" → ".join(f"`{n}`" for n in p))
    else:
        st.caption("No path to a known-illicit or feed-listed node within the hop limit.")
    flow_page = _page_ref("Fund-flow / explanation")
    if flow_page is not None:
        st.page_link(flow_page, label="Open the explanation graph for this entity",
                     icon=":material/hub:")

    with st.expander("Full forensic report"):
        st.code(r.get("narrative", ""), language=None)


def entity_rows(reports: list[dict]) -> list[dict]:
    """One table row per flagged entity (Entity investigation table)."""
    return [{
        "node": r["node_id"],
        "risk": float(r.get("risk_score", 0.0)),
        "time step": r.get("time_step"),
        "attribution": r.get("actor") or "unattributed",
        "wallets": _wallet_count(r),
        "explainer": r.get("explainer") or "-",
        "fidelity": r.get("fidelity"),
        "money trail": "yes" if r.get("fund_flow_paths") else "no",
    } for r in reports]


def _wallet_count(r: dict) -> str:
    """'2 in → 3 out' (sending → receiving addresses), or '-' when unknown."""
    wi, wo = r.get("wallets_in"), r.get("wallets_out")
    if wi is None and wo is None:     # older reports.json: one combined list
        return str(len(r.get("wallets") or [])) if r.get("wallets") else "-"
    return f"{len(wi or [])} in → {len(wo or [])} out" if (wi or wo) else "-"


def _addr_list(addrs: list[str], limit: int = 5) -> str:
    shown = ", ".join(f"`{a}`" for a in addrs[:limit])
    return shown + (f" … (+{len(addrs) - limit} more)" if len(addrs) > limit else "")


def _entity_table(st, reports: list[dict]) -> dict:
    """Sortable table of flagged entities; clicking a row selects it (shared with
    the other pages through session state / the ?entity= URL parameter)."""
    import pandas as pd

    ids = [r["node_id"] for r in reports]
    qp = st.query_params.get("entity")
    if qp and qp.isdigit() and int(qp) in ids and ENTITY_KEY not in st.session_state:
        st.session_state[ENTITY_KEY] = int(qp)
    event = st.dataframe(
        pd.DataFrame(entity_rows(reports)), hide_index=True, use_container_width=True,
        height=min(400, 38 + 35 * len(reports)), on_select="rerun",
        selection_mode="single-row", key="ent_table",
        column_config={
            "node": st.column_config.NumberColumn("node", format="%d"),
            "risk": st.column_config.ProgressColumn("risk", min_value=0.0, max_value=1.0,
                                                    format="%.3f"),
            "time step": st.column_config.NumberColumn(format="%d"),
            "fidelity": st.column_config.NumberColumn(format="%.3f"),
            "wallets": st.column_config.TextColumn(
                help="Bitcoin addresses that sent (in) and received (out) this transaction"),
            "money trail": st.column_config.TextColumn(
                help="Whether a path to known-illicit / feed-listed activity was traced"),
        })
    rows = event.selection.rows if event is not None else []
    if rows:
        st.session_state[ENTITY_KEY] = ids[rows[0]]
    cur = st.session_state.get(ENTITY_KEY)
    if cur not in ids:
        cur = ids[0]
        st.session_state[ENTITY_KEY] = cur
    st.query_params["entity"] = str(cur)
    st.caption(f"Click a row to investigate it. Showing **node {cur}**.")
    return next(r for r in reports if r["node_id"] == cur)


def _feature_reasons(st, r: dict) -> None:
    """Bar chart: which input features raised / lowered this entity's score."""
    feats = r.get("top_features") or []
    if not feats:
        return
    import altair as alt
    import pandas as pd

    st.subheader("Why the detector flagged it")
    df = pd.DataFrame(feats)
    df["effect"] = ["raised the score" if c > 0 else "lowered the score"
                    for c in df["contribution"]]
    chart = alt.Chart(df).mark_bar().encode(
        x=alt.X("contribution:Q", title="Change in risk score caused by this feature"),
        y=alt.Y("feature:N", sort=alt.EncodingSortField("contribution", op="sum",
                                                       order="descending"), title=None),
        color=alt.Color("effect:N", scale=alt.Scale(
            domain=["raised the score", "lowered the score"], range=["#b42318", "#2e77d0"])),
        tooltip=["feature", alt.Tooltip("value:Q", format=".3f"),
                 alt.Tooltip("median:Q", format=".3f", title="typical (training median)"),
                 alt.Tooltip("contribution:Q", format="+.3f")])
    st.altair_chart(chart.properties(height=40 + 28 * len(df)), use_container_width=True)
    st.caption("Each bar: how much the risk score drops when that one feature is reset to its "
               "typical (training-median) value. Elliptic's features are anonymised by the "
               "dataset authors: `local_*` describe the transaction itself, `agg_*` its "
               "neighbourhood.")


def _coverage_panel(st, summary: dict) -> None:
    """Why most flagged entities are unattributed: Member 5's coverage numbers."""
    cov = load_coverage()
    with st.expander("Why are so few entities attributed?", icon=":material/info:",
                     expanded=not summary.get("attributed")):
        if cov is None:
            st.markdown("Attribution needs a flagged wallet to appear on a threat-intelligence "
                        "feed. Run `scripts/run_attribution.py --scores "
                        "artifacts/scores_wallets.npy` to measure how often that happens.")
            return
        st.markdown(
            f"Threat-intelligence feeds list known criminal wallets, but very few of them ever "
            f"appear in this dataset: only **{cov.get('feed_wallets_in_graph', 0)} feed-listed "
            f"wallets** exist in the Elliptic++ wallet graph at all. The wallet detector flagged "
            f"{cov.get('flagged_wallets', 0):,} wallets; **{cov.get('flagged_with_feed_hit', 0)}** "
            f"of them are on a feed (coverage {cov.get('coverage', 0):.4%}). So most flags stay "
            "*unattributed*: the pipeline groups them with wallets that behave alike instead of "
            "inventing an actor.")
        c = st.columns(4)
        c[0].metric("Feed wallets in graph", cov.get("feed_wallets_in_graph", 0))
        c[1].metric("Flagged + on a feed", cov.get("flagged_with_feed_hit", 0))
        c[2].metric("Named actor clusters", cov.get("attributed_clusters", 0))
        c[3].metric("Clusters with ATT&CK", cov.get("with_attack_technique", 0))
        clusters = load(f"{REPORTS}/attribution/clusters.json") or []
        named = [c for c in clusters if c.get("label")]
        if named:
            import pandas as pd

            st.dataframe(pd.DataFrame([{
                "actor": c["label"], "wallets": len(c.get("wallets") or []),
                "ATT&CK": ", ".join(c.get("attack_techniques") or []) or "-"} for c in named]),
                hide_index=True, use_container_width=True)
        st.caption(f"Source: {cov.get('flag_source', 'run_attribution.py')}. The transaction "
                   "reports above use the transaction graph, where these wallets rarely occur.")


def _page_ref(label: str):
    """st.Page object registered by app.main() under `label` (for st.page_link)."""
    return NAV.get(label)


def fund_flow_view() -> None:
    """Interactive fund-flow / explanation subgraph (Requirements 9.3, 9.5)."""
    st = _st()
    st.header("Fund-flow / explanation")
    reports = load_reports()
    if not reports:
        st.info("Stage unavailable: no forensic reports yet. Run `scripts/demo.py`.")
        return
    expl_all = load(f"{REPORTS}/explanation.json") or {}
    _guide(st, HOW_FLOW)
    r = _entity_picker(st, reports, key="flow_pick")
    expl = expl_all.get(str(r["node_id"]))
    fid, n_sub = r.get("fidelity"), len(r.get("explanation_subgraph") or [])
    if fid is not None and n_sub:
        st.markdown(f"**In plain words:** the model's decision on transaction `{r['node_id']}` "
                    f"can be explained by just **{n_sub} transaction(s)** around it, which keep "
                    f"**{float(fid):.0%}** of its score.")

    c = st.columns(3)
    c[0].metric("Fidelity", _f3(fid),
                help="If the model saw only the drawn transactions, how much of the score is "
                     "kept. Close to 1 = the drawing captures the real reason.")
    c[1].metric("Sparsity", _f3(r.get("sparsity")),
                help="Share of the neighbourhood cut away. Higher = smaller, more focused "
                     "explanation.")
    c[2].metric("Subgraph nodes", n_sub, help="Transactions in the explanation drawing.")

    st.graphviz_chart(explanation_dot(r["node_id"], expl, r), use_container_width=False)
    st.caption("🔴 illicit · 🔵 licit · ⚪ unknown label · gold ring = selected entity · "
               "gold edges = traced fund-flow path" +
               ("" if expl else " · edges between subgraph nodes not available "
                "(re-run `scripts/demo.py` to write `explanation.json`)"))
    if expl:
        with st.expander("Raw explanation data"):
            st.json(expl)


def synthetic_validation() -> None:
    """Real-vs-synthetic distribution quality (Requirements 3.5, 3.6)."""
    st = _st()
    st.header("Synthetic-data validation")
    rep = load_synth_report()
    if rep is None:
        st.warning("Stage unavailable: no `artifacts/synth/validation_report.json`.")
        return
    import pandas as pd

    deltas = [(m.get("method"), m.get("ablation_delta")) for m in rep.get("methods", [])
              if m.get("ablation_delta") is not None]
    summ = None
    if deltas:
        bm, bd = max(deltas, key=lambda kv: kv[1])
        summ = (f"The biggest improvement from adding fake illicit examples was **{bd:+.4f} "
                f"AUPRC** ({method_name(bm)}).")
        if abs(bd) < 0.01:
            summ += (" That is tiny, so synthetic data barely changes detector quality on this "
                     "dataset.")
    _guide(st, HOW_SYNTH, summ)

    recs = rep.get("recommendation") or []
    if recs:
        st.subheader("Recommendation")
        for line in recs:
            st.markdown(f"- {line}")

    thr = rep.get("thresholds") or {}
    nf = (rep.get("noise_floor") or {}).get("feature") or {}
    st.subheader("Generator comparison")
    st.caption(
        f"Pass thresholds: MMD ≤ {thr.get('mmd_max', '?')}, Wasserstein-1 ≤ "
        f"{thr.get('wasserstein_max', '?')}. Real-vs-real noise floor: C2ST "
        f"{nf.get('c2st_auc', float('nan')):.3f}, MMD {nf.get('mmd', float('nan')):.3f}, "
        f"W1 {nf.get('w1', float('nan')):.3f}. C2ST AUC near 0.5 means the classifier "
        f"can't tell synthetic from real. Baseline val AUPRC (no synthetic data): "
        f"{rep.get('ablation_baseline_val_auprc', float('nan')):.4f}.")

    def _ok(b):
        return None if b is None else bool(b)

    rows = []
    for m in rep.get("methods", []):
        f = m.get("feature") or {}
        s = m.get("structure") if isinstance(m.get("structure"), dict) else None
        rows.append({
            "Method": method_name(m.get("method")),
            "C2ST AUC": f.get("c2st_auc"),
            "MMD": f.get("mmd"), "MMD pass": pass_mark(_ok(f.get("mmd_pass"))),
            "W1": f.get("w1"), "W1 pass": pass_mark(_ok(f.get("w1_pass"))),
            "Degree pass": pass_mark(_ok(s["degree"].get("w1_pass")) if s else None),
            "Clustering pass": pass_mark(_ok(s["clustering"].get("w1_pass")) if s else None),
            "Δ val AUPRC": m.get("ablation_delta"),
            "Synthetic edges": m.get("synthetic_edges", 0),
            "Fit (s)": m.get("fit_seconds"),
        })
    df = pd.DataFrame(rows)
    num = st.column_config.NumberColumn
    st.dataframe(df, hide_index=True, use_container_width=True, column_config={
        "C2ST AUC": num(format="%.3f", help="Can a classifier tell fake from real? 0.5 = no "
                        "(good), 1.0 = fakes are obvious"),
        "MMD": num(format="%.3f", help="Distance between real and fake data; lower is better"),
        "W1": num(format="%.3f", help="Another real-vs-fake distance; lower is better"),
        "MMD pass": st.column_config.TextColumn(help="MMD under the pass threshold"),
        "W1 pass": st.column_config.TextColumn(help="W1 under the pass threshold"),
        "Δ val AUPRC": num(format="%+.4f", help="Change vs baseline when the synthetic "
                           "data is added to training"),
        "Fit (s)": num(format="%.1f"),
        "Degree pass": st.column_config.TextColumn(
            help="Realistic node degrees? — = tabular generator, it makes no edges"),
        "Clustering pass": st.column_config.TextColumn(
            help="Realistic clustering? — = tabular generator, it makes no edges"),
    })

    dig = next((m for m in rep.get("methods", []) if m.get("subgraph_quality")), None)
    if dig:
        q = dig["subgraph_quality"]
        st.subheader(f"{method_name(dig['method'])} subgraph quality")
        c = st.columns(4)
        c[0].metric("Validity", f"{q.get('validity', 0):.1%}",
                    help="Share of generated subgraphs that are well formed")
        c[1].metric("Uniqueness", f"{q.get('uniqueness', 0):.1%}",
                    help="Share that are not duplicates of each other")
        c[2].metric("Novelty", f"{q.get('novelty', 0):.1%}",
                    help="Share that are not copies of real subgraphs")
        c[3].metric("Typology match", f"{q.get('typology_match', 0):.1%}",
                    help="Share shaped like a known laundering pattern (peel chain, fan-out...)")
        tc = q.get("typology_counts") or {}
        if tc:
            st.bar_chart(pd.Series(tc, name="subgraphs"), horizontal=True, height=200)

    plot_dir = f"{ARTIFACTS}/synth/plots"
    imgs = sorted(glob.glob(os.path.join(plot_dir, "*.png"))) if os.path.isdir(plot_dir) else []
    if imgs:
        st.subheader("Distribution plots")
        titles = [os.path.splitext(os.path.basename(p))[0].replace("_", " ").title()
                  .replace("Mmd", "MMD").replace("Graphsmote", "GraphSMOTE")
                  .replace("Digress", "DiGress") for p in imgs]
        for tab, img in zip(st.tabs(titles), imgs):
            tab.image(img, use_container_width=True)

    _augmentation_results(st)

    with st.expander("Raw validation report (JSON)"):
        st.json(rep, expanded=False)


def downloads() -> None:
    """Per-entity STIX bundle + forensic report downloads (Requirements 8.1, 9.5)."""
    st = _st()
    st.header("Downloads")
    files = (
        ("Combined STIX 2.1 bundle", f"{REPORTS}/stix.json",
         "All flagged wallets as STIX indicators, addresses and relationships."),
        ("Forensic reports (Markdown)", f"{REPORTS}/report.md",
         "Narrative report for every flagged entity."),
        ("Forensic reports (JSON)", f"{REPORTS}/reports.json",
         "Structured per-entity reports (risk, attribution, fund flow, explanation)."),
        ("Run summary", f"{REPORTS}/summary.json", "Detector, seed, data fingerprint, counts."),
    )
    present = [(lab, p, d) for lab, p, d in files if os.path.exists(p)]
    reports = load_reports()
    if not present and not reports:
        st.info("Stage unavailable: no STIX bundles or reports to download yet. "
                "Run `scripts/demo.py`.")
        return

    _guide(st, HOW_DOWNLOADS)
    st.subheader("Full run")
    for lab, path, desc in present:
        c1, c2 = st.columns([3, 1])
        size = os.path.getsize(path)
        c1.markdown(f"**{lab}** · `{os.path.basename(path)}` · {size / 1024:.1f} KB  \n{desc}")
        with open(path, "rb") as fh:
            c2.download_button("Download", fh.read(), file_name=os.path.basename(path),
                               key=f"dl_{path}", use_container_width=True)

    if reports:
        st.subheader("Single entity")
        r = _entity_picker(st, reports, key="dl_pick")
        nid = r["node_id"]
        c1, c2 = st.columns(2)
        c1.download_button("Forensic report (.md)", r.get("narrative", "").encode(),
                           file_name=f"report_node_{nid}.md", use_container_width=True)
        bundle = entity_stix_bundle(load(f"{REPORTS}/stix.json") or {}, r.get("wallets") or [])
        if bundle:
            c2.download_button("STIX bundle (.json)", json.dumps(bundle, indent=2).encode(),
                               file_name=f"stix_node_{nid}.json", use_container_width=True)
        else:
            c2.button("STIX bundle (.json)", disabled=True, use_container_width=True,
                      help="No wallet address is linked to this entity, so it has no "
                           "STIX objects of its own; use the combined bundle above.")


# --------------------------------------------------------------------------- #
# synthetic augmentation: real detectors retrained on augmented graphs
# --------------------------------------------------------------------------- #
def load_augmented_results(root: str = f"{ARTIFACTS}/results_aug") -> dict[str, dict]:
    """generator -> {model_id -> result} from ``train_detect.py --results
    artifacts/results_aug/<generator>`` runs on the augmented graphs."""
    out = {}
    if os.path.isdir(root):
        for d in sorted(os.listdir(root)):
            res = load_results(os.path.join(root, d))
            if res:
                out[d] = res
    return out


def augmentation_table(real: dict, aug: dict[str, dict]) -> list[dict]:
    """One row per (model, training data): test/val AUPRC and the change vs real."""
    rows = []
    for mid, r in real.items():
        rows.append({"model": mid, "training data": "real only",
                     "test AUPRC": r.get("auprc"), "val AUPRC": r.get("val_auprc"),
                     "Δ test AUPRC": 0.0})
        for gen, res in aug.items():
            a = res.get(mid)
            if a is None:
                continue
            rows.append({"model": mid, "training data": f"+ {method_name(gen)}",
                         "test AUPRC": a.get("auprc"), "val AUPRC": a.get("val_auprc"),
                         "Δ test AUPRC": (a.get("auprc") or 0.0) - (r.get("auprc") or 0.0)})
    return rows


def _augmentation_results(st) -> None:
    import altair as alt
    import pandas as pd

    st.subheader("Does synthetic data help the real detectors?")
    real, aug = load_results(), load_augmented_results()
    if not aug:
        st.caption("Not measured yet. Train every detector on an augmented graph, e.g. "
                   "`python scripts/train_detect.py --graph artifacts/synth/graphsmote/graph "
                   "--split artifacts/synth/graphsmote/splits --results "
                   "artifacts/results_aug/graphsmote --checkpoints=`.")
        return
    df = pd.DataFrame(augmentation_table(real, aug))
    df["model"] = df["model"].map(_name)
    order = ["real only"] + [f"+ {method_name(g)}" for g in aug]
    chart = alt.Chart(df).mark_bar().encode(
        y=alt.Y("model:N", title=None, axis=alt.Axis(labelLimit=260)),
        yOffset=alt.YOffset("training data:N", sort=order),
        x=alt.X("test AUPRC:Q", scale=alt.Scale(domain=[0, 1])),
        color=alt.Color("training data:N", sort=order),
        tooltip=["model", "training data", alt.Tooltip("test AUPRC:Q", format=".4f"),
                 alt.Tooltip("Δ test AUPRC:Q", format="+.4f")])
    st.altair_chart(chart.properties(height=36 * len(df)), use_container_width=True)
    synth_rows = df[df["training data"] != "real only"].sort_values("Δ test AUPRC")
    if not synth_rows.empty:
        best, worst = synth_rows.iloc[-1], synth_rows.iloc[0]
        st.caption(
            "Every detector retrained with synthetic illicit examples added to its *training* "
            "data only; validation and test stay 100% real, so the bars are directly comparable. "
            f"Biggest gain: **{best['model']} {best['training data']}** "
            f"({best['Δ test AUPRC']:+.3f} AUPRC); biggest loss: **{worst['model']} "
            f"{worst['training data']}** ({worst['Δ test AUPRC']:+.3f}).")
    with st.expander("All numbers"):
        st.dataframe(df, hide_index=True, use_container_width=True, column_config={
            "test AUPRC": st.column_config.NumberColumn(format="%.4f"),
            "val AUPRC": st.column_config.NumberColumn(format="%.4f"),
            "Δ test AUPRC": st.column_config.NumberColumn(format="%+.4f")})


# --------------------------------------------------------------------------- #
# wallets: the Elliptic++ wallet graph, where CTI attribution actually lands
# --------------------------------------------------------------------------- #
WALLETS = f"{ARTIFACTS}/wallets"

HOW_WALLETS = """
The other batch pages work on **transactions**. This page uses the **Elliptic++ wallet graph**:
one node per Bitcoin address, linked when money moves between them. Threat-intelligence feeds
list *addresses*, so this is where attribution can actually happen.

- **Top row**: size of the wallet dataset and how rare illicit wallets are.
- **Wallet detector**: a GraphSAGE model scored on wallets it never saw. *Flagged at 0.5* is the
  share of wallets whose risk score reaches the default threshold; if that is far above the real
  illicit share, the threshold needs calibrating before the scores are used.
- **Score distribution**: how the risk scores of known illicit and licit wallets spread out. Good
  separation = illicit bars on the right, licit on the left.
- **Named actors**: wallets that appear on a CTI feed (Ransomwhere, CryptoScamDB, OFAC), the group
  each belongs to, its ATT&CK techniques, and a STIX 2.1 bundle to download.
"""


@_cache
def _wallet_scores(path: str, labels_path: str, mtime: float):
    import numpy as np

    return np.load(path), np.load(labels_path)


def wallet_flag_stats(scores, labels, threshold: float = 0.5) -> dict:
    """Share of wallets flagged at `threshold`, overall and per known label."""
    import numpy as np

    s, y = np.asarray(scores, dtype=float), np.asarray(labels)
    flag = s >= threshold
    out = {"n": int(s.size), "flagged": int(flag.sum()), "flag_rate": float(flag.mean())}
    for name, v in (("illicit", 1), ("licit", 0)):
        m = y == v
        out[f"{name}_flag_rate"] = float(flag[m].mean()) if m.any() else None
    return out


def wallets() -> None:
    """Wallet-level detection + CTI attribution (Elliptic++ wallets)."""
    st = _st()
    st.header("Wallets")
    dr = load(f"{WALLETS}/data_report.json")
    if dr is None:
        st.warning("Stage unavailable: no `artifacts/wallets/data_report.json`. Build the wallet "
                   "graph with `scripts/build_data.py` (dataset `elliptic++wallets`).")
        return
    import altair as alt
    import numpy as np
    import pandas as pd

    g = dr.get("graph") or {}
    lc = g.get("label_counts") or {}
    n_nodes = max(1, int(g.get("num_nodes") or 1))
    illicit_share = lc.get("illicit", 0) / n_nodes
    res = (load_results(f"{ARTIFACTS}/results_wallets") or {}).get("wallet_graphsage")
    cov = load_coverage()
    scores_p, labels_p = f"{ARTIFACTS}/scores_wallets.npy", f"{WALLETS}/graph/labels.npy"
    sc = lab = stats = None
    if os.path.exists(scores_p) and os.path.exists(labels_p):
        sc, lab = _wallet_scores(scores_p, labels_p, _mtime(scores_p))
        if len(sc) == len(lab):
            stats = wallet_flag_stats(sc, lab)

    parts = [f"The wallet graph holds **{g.get('num_nodes', 0):,} Bitcoin addresses**; "
             f"{lc.get('illicit', 0):,} are labelled illicit "
             f"({(g.get('class_imbalance') or {}).get('illicit_to_licit', '?')} illicit : licit)."]
    if res:
        parts.append(f"The wallet detector reaches test AUPRC **{res.get('auprc', 0):.2f}**.")
    if stats:
        parts.append(f"At the default 0.5 threshold it flags **{stats['flag_rate']:.0%}** of all "
                     f"wallets, while only {illicit_share:.1%} are known illicit, so its threshold "
                     "needs calibrating.")
    if cov:
        parts.append(f"Only **{cov.get('feed_wallets_in_graph', 0)}** wallets on the CTI feeds "
                     f"appear in this graph; they form {cov.get('attributed_clusters', 0)} named "
                     "actors.")
    _guide(st, HOW_WALLETS, " ".join(parts))

    c = st.columns(4)
    c[0].metric("Wallets", f"{g.get('num_nodes', 0):,}")
    c[1].metric("Links (payments)", f"{g.get('num_edges', 0):,}")
    c[2].metric("Illicit wallets", f"{lc.get('illicit', 0):,}")
    c[3].metric("Illicit : licit", (g.get("class_imbalance") or {}).get("illicit_to_licit", "-"))

    st.subheader("Wallet detector")
    if res:
        op = _best_operating_point(res)
        c = st.columns(4)
        c[0].metric("Test AUPRC", f"{res.get('auprc', 0):.4f}")
        c[1].metric("Best illicit F1", f"{op[1]:.4f}" if op else "-")
        c[2].metric("Precision / recall",
                    f"{op[2]:.2f} / {op[3]:.2f}" if op and op[2] is not None else "-",
                    help="At its best-F1 threshold")
        if stats:
            c[3].metric("Flagged at 0.5", f"{stats['flag_rate']:.0%}",
                        help=f"{stats['flagged']:,} of {stats['n']:,} wallets have a risk score "
                             "of 0.5 or more")
    else:
        st.caption("No wallet detector results (`artifacts/results_wallets/`). Run "
                   "`scripts/train_wallet_detector.py`.")
    if stats:
        if stats["flag_rate"] > 5 * illicit_share:
            st.warning(
                f"**Threshold not calibrated:** {stats['flag_rate']:.0%} of wallets reach 0.5, "
                f"including {stats['licit_flag_rate']:.0%} of known-licit ones (and "
                f"{stats['illicit_flag_rate']:.0%} of known-illicit). Pick the threshold on the "
                "validation split before using these scores for attribution.",
                icon=":material/tune:")
        bins = np.linspace(0, 1, 21)
        rows = []
        for name, v in (("illicit", 1), ("licit", 0)):
            h, _ = np.histogram(sc[lab == v], bins=bins)
            rows += [{"label": name, "risk score": f"{bins[i]:.2f}",
                      "share of wallets": h[i] / max(1, h.sum())} for i in range(len(h))]
        hist = alt.Chart(pd.DataFrame(rows)).mark_bar(opacity=0.8).encode(
            x=alt.X("risk score:O", title="Risk score (bin start)"),
            y=alt.Y("share of wallets:Q", stack=None, axis=alt.Axis(format="%")),
            color=alt.Color("label:N", scale=alt.Scale(domain=["illicit", "licit"],
                                                       range=["#b42318", "#2e77d0"])),
            tooltip=["label", "risk score", alt.Tooltip("share of wallets:Q", format=".1%")])
        st.altair_chart(hist.properties(height=240), use_container_width=True)
        st.caption("Risk-score distribution of wallets with a known label, each label scaled to "
                   "100%. Overlap between red and blue is where the detector confuses them.")

    st.subheader("Named actors (CTI attribution)")
    clusters = load(f"{REPORTS}/attribution/clusters.json") or []
    named = [c for c in clusters if c.get("label")]
    if not named:
        st.caption("No attribution run yet. `python scripts/run_attribution.py --scores "
                   "artifacts/scores_wallets.npy`.")
    else:
        st.dataframe(pd.DataFrame([{
            "actor": c["label"], "wallets": len(c.get("wallets") or []),
            "ATT&CK": ", ".join(c.get("attack_techniques") or []) or "-",
            "addresses": ", ".join((c.get("wallets") or [])[:3])} for c in named]),
            hide_index=True, use_container_width=True)
        pick = st.selectbox("STIX 2.1 bundle for", named, key="actor_pick",
                            format_func=lambda c: f"{c['label']} ({c['actor_id']})")
        path = f"{REPORTS}/attribution/stix/{pick['actor_id']}.json"
        if os.path.exists(path):
            with open(path, "rb") as fh:
                st.download_button(f"Download {pick['label']} STIX bundle", fh.read(),
                                   file_name=f"{pick['actor_id']}.json", key="actor_dl")
        else:
            st.caption("No bundle file for this actor.")
    al = dr.get("address_alignment") or {}
    if al.get("feeds"):
        st.subheader("How many feed entries are in the graph?")
        st.dataframe(pd.DataFrame([{
            "feed": f, "entries": v.get("entries"), "valid addresses": v.get("valid_unique"),
            "found in wallet graph": v.get("matched_nodes")} for f, v in al["feeds"].items()]),
            hide_index=True, use_container_width=True)
        st.caption("Most feed entries never appear in Elliptic++: the feeds cover other years "
                   "and other coins (CryptoScamDB is mostly Ethereum), so attribution coverage "
                   "is low by nature, not because matching fails.")


# --------------------------------------------------------------------------- #
# reproduce: data provenance, artifact freshness, commands, system diagram
# --------------------------------------------------------------------------- #
#: (step, command, what it writes) in run order
REPRO_STEPS = [
    ("1. Fetch the raw data", "python scripts/fetch_data.py",
     "data/raw/ (Elliptic++, OFAC, Ransomwhere, CryptoScamDB) + MANIFEST.json"),
    ("2. Build the graphs", "python scripts/build_data.py --config configs/default.yaml",
     "artifacts/graph, splits, wallets/, address + feed indexes, data_report.json"),
    ("3. Generate + validate synthetic data", "python scripts/run_synth.py",
     "artifacts/synth/<generator>/ + validation_report.json + plots"),
    ("4. Train + compare detectors", "python scripts/train_detect.py",
     "artifacts/results/, checkpoints/ (winner chosen on validation), results/curves/"),
    ("5. Detectors on synthetic-augmented data",
     "python scripts/train_detect.py --graph artifacts/synth/graphsmote/graph "
     "--split artifacts/synth/graphsmote/splits --results artifacts/results_aug/graphsmote "
     "--checkpoints=",
     "artifacts/results_aug/<generator>/ (repeat for digress, smote ...)"),
    ("6. Wallet detector", "python scripts/train_wallet_detector.py",
     "artifacts/results_wallets/, scores_wallets.npy"),
    ("7. Attribution coverage",
     "python scripts/run_attribution.py --scores artifacts/scores_wallets.npy",
     "artifacts/reports/attribution/ (coverage, named actors, STIX per actor)"),
    ("8. End-to-end demo", "python scripts/demo.py --seed 42",
     "artifacts/reports/ (forensic reports, STIX), stream/replay.json"),
    ("9. Everything at once (dashboard + live demo)",
     "powershell -ExecutionPolicy Bypass -File scripts\\docker.ps1 start",
     "runs step 8 in the background, serves this dashboard on http://localhost:8501 and "
     "starts the live regtest chain; attack / status / logs / reset are on Demo control. "
     "Stop with `scripts\\docker.ps1 stop` (WSL/macOS: scripts/docker.sh)"),
]

#: artifacts whose age is shown (label, path)
REPRO_ARTIFACTS = [
    ("Transaction graph report", f"{ARTIFACTS}/data_report.json"),
    ("Wallet graph report", f"{ARTIFACTS}/wallets/data_report.json"),
    ("Synthetic-data report", f"{ARTIFACTS}/synth/validation_report.json"),
    ("Detector results", f"{ARTIFACTS}/results/random_forest.json"),
    ("Selected detector", f"{ARTIFACTS}/checkpoints/winner.json"),
    ("Augmented-data results", f"{ARTIFACTS}/results_aug"),
    ("Wallet detector", f"{ARTIFACTS}/results_wallets/wallet_graphsage.json"),
    ("Attribution coverage", f"{REPORTS}/attribution/coverage.json"),
    ("Forensic reports", f"{REPORTS}/reports.json"),
    ("Stream replay", f"{ARTIFACTS}/stream/replay.json"),
    ("Live monitor state", f"{ARTIFACTS}/live/state.json"),
]

PIPELINE_DOT = """digraph P {
rankdir=LR; bgcolor="transparent"; nodesep=0.25; ranksep=0.45;
node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=11,
      fillcolor="#e4e7ec", color="#adbac7"];
edge [color="#888888"];
raw [label="Raw data\\nElliptic++ · OFAC\\nRansomwhere · CryptoScamDB", fillcolor="#d0e1f9"];
build [label="Data engineering\\n(build_data)"];
synth [label="Synthetic data\\nSMOTE · GraphSMOTE\\nCTGAN · TVAE · DiGress"];
detect [label="Detection\\nRF · IF · GraphSAGE\\nTemporal GNN · Contrastive"];
attr [label="Attribution\\nfeed match · clustering\\nATT&CK · STIX 2.1"];
expl [label="Explanation\\nSubgraphX · fund flow\\nforensic report"];
stream [label="Streaming scorer\\n(sliding window)"];
live [label="Live regtest chain\\nsimulator + monitor", fillcolor="#fde2c8"];
dash [label="Dashboard", fillcolor="#d3f0d8"];
raw -> build -> detect -> attr -> expl -> dash;
build -> synth -> detect;
detect -> stream -> dash;
live -> dash;
}"""


def manifest_rows(manifest: dict) -> list[dict]:
    """MANIFEST.json -> table rows (source, file, size MB, fetched, sha256 prefix)."""
    rows = []
    for k, v in sorted((manifest or {}).items()):
        parts = k.replace("\\", "/").split("/")
        rows.append({"source": parts[0] if len(parts) > 1 else "-", "file": parts[-1],
                     "size (MB)": round((v.get("bytes") or 0) / 1e6, 1),
                     "fetched (UTC)": str(v.get("fetched_utc", ""))[:16].replace("T", " "),
                     "sha256": str(v.get("sha256", ""))[:12] + "…"})
    return rows


def reproduce() -> None:
    """How to reproduce every number on this dashboard."""
    st = _st()
    st.header("Reproduce")
    from datetime import datetime, timezone

    import pandas as pd

    _guide(st, """
Every page reads files that a script wrote; nothing is trained or scored live. This page lists
the scripts in run order, where the raw data came from (with checksums), how old each result
file is, and how the parts fit together. Re-running the scripts with the same seed (42)
reproduces the same files.
""", "Everything on this dashboard can be rebuilt from the raw data with the commands below, "
       "in order. Data sources are pinned by SHA-256 checksum, and the seed is fixed at 42.")

    st.subheader("System overview")
    st.graphviz_chart(PIPELINE_DOT, use_container_width=True)

    st.subheader("Commands, in order")
    for step, cmd, writes in REPRO_STEPS:
        st.markdown(f"**{step}** → {writes}")
        st.code(cmd, language="bash")

    st.subheader("Data sources")
    man = _load_json("data/raw/MANIFEST.json")
    if man:
        st.dataframe(pd.DataFrame(manifest_rows(man)), hide_index=True,
                     use_container_width=True)
        st.caption("From `data/raw/MANIFEST.json`, written by `scripts/fetch_data.py`. The raw "
                   "files are not in the repository; the checksums pin exactly which versions "
                   "were used.")
    else:
        st.caption("`data/raw/MANIFEST.json` not found: run `scripts/fetch_data.py`.")
    for label, path in (("Transaction graph", f"{ARTIFACTS}/data_report.json"),
                        ("Wallet graph", f"{WALLETS}/data_report.json")):
        dr = load(path)
        if dr:
            g = dr.get("graph") or {}
            cl = g.get("cleaning") or {}
            done = [f"{k.replace('_', ' ')} {v:,}" for k, v in cl.items()
                    if isinstance(v, int) and v and k != "edges_raw"]
            st.markdown(f"**{label}** · fingerprint `{str(dr.get('fingerprint', '?'))[:16]}` · "
                        f"{g.get('num_nodes', 0):,} nodes · {g.get('num_edges', 0):,} edges · "
                        f"{g.get('num_features', '?')} features"
                        + (f" · cleaning: {', '.join(done)}" if done else ""))

    st.subheader("How fresh is each result?")
    now = datetime.now(timezone.utc)
    rows = []
    for label, path in REPRO_ARTIFACTS:
        if os.path.exists(path):
            t = datetime.fromtimestamp(os.path.getmtime(path), timezone.utc)
            rows.append({"result": label, "file": path,
                         "written (UTC)": t.strftime("%Y-%m-%d %H:%M"),
                         "age": _ago((now - t).total_seconds())})
        else:
            rows.append({"result": label, "file": path, "written (UTC)": "missing", "age": "-"})
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    st.caption("If a downstream result (e.g. forensic reports) is older than what it depends on "
               "(e.g. detector results), re-run its step above.")


# --------------------------------------------------------------------------- #
# live regtest demo (bfp.chain) - reads artifacts/live/ written by the monitor
# --------------------------------------------------------------------------- #
LIVE = f"{ARTIFACTS}/live"


def load_live() -> dict:
    """Everything the live monitor + simulator wrote ({} parts when absent)."""
    return {
        "state": _load_json(f"{LIVE}/state.json"),
        "alerts": _load_json(f"{LIVE}/alerts.json") or [],
        "graph": _load_json(f"{LIVE}/graph.json") or {"nodes": [], "edges": []},
        "timeline": _load_json(f"{LIVE}/timeline.json") or [],
        "sim": _load_json(f"{LIVE}/simulator.json"),
        "stix": _load_json(f"{LIVE}/stix.json"),
    }


def live_neighbourhood(graph: dict, address: str, hops: int) -> set[int]:
    """Node ids within `hops` payments (either direction) of `address`."""
    start = next((n["id"] for n in graph.get("nodes", []) if n["address"] == address), None)
    if start is None:
        return set()
    adj: dict[int, set[int]] = {}
    for e in graph.get("edges", []):
        adj.setdefault(e["src"], set()).add(e["dst"])
        adj.setdefault(e["dst"], set()).add(e["src"])
    seen, frontier = {start}, {start}
    for _ in range(hops):
        frontier = {m for n in frontier for m in adj.get(n, ())} - seen
        if not frontier:
            break
        seen |= frontier
    return seen


def live_graph_dot(graph: dict, selected: str | None = None, max_nodes: int = 80,
                   only: set[int] | None = None) -> str:
    """Graphviz DOT of the live alert neighbourhood (listed / flagged / other).

    `only` restricts the drawing to those node ids (e.g. ``live_neighbourhood``)."""
    nodes = [n for n in graph.get("nodes", []) if only is None or n["id"] in only][:max_nodes]
    keep = {n["id"] for n in nodes}
    big = only is not None and len(nodes) <= 40     # focused view: larger text
    fs, efs = (14, 12) if big else (9, 8)
    lines = ["digraph G {", 'rankdir=LR; bgcolor="transparent"; nodesep=0.3; ranksep=0.6;',
             f'node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize={fs}];',
             f'edge [fontname="Helvetica", fontsize={efs}, color="#888888", fontcolor="#aaaaaa"];']
    for n in nodes:
        addr = n["address"]
        label = f"{addr[:10]}..{addr[-4:]}"
        if n.get("listed"):
            fill, font, extra = "#b42318", "white", ", peripheries=2"
            label += "\\nCTI-listed"
        elif n.get("score") is not None:
            fill, font, extra = "#f79009", "black", ""
            label += f"\\nrisk {n['score']:.2f}"
        else:
            fill, font, extra = "#e4e7ec", "black", ""
        if n.get("taint_hops") not in (None, 0):
            label += f" | {n['taint_hops']} hop(s)"
        if addr == selected:
            extra += ', penwidth=3, color="#155eef"'
        lines.append(f'n{n["id"]} [label="{label}", fillcolor="{fill}", fontcolor="{font}"{extra}];')
    for e in graph.get("edges", []):
        if e["src"] in keep and e["dst"] in keep:
            lines.append(f'n{e["src"]} -> n{e["dst"]} [label="{e["btc"]:.3f}"];')
    lines.append("}")
    return "\n".join(lines)


#: simulator role -> laundering stage, in campaign order
STAGE_LABELS = {
    "ransom_address": "1. Ransom address (on the CTI feed)",
    "peel_hop": "2. Peel-chain hop",
    "peel_cash_out": "2b. Peeled-off change",
    "mule": "3. Mule (fan-out)",
    "consolidation": "4. Consolidation (sweep)",
    "exchange_deposit_receiving_illicit": "5. Exchange deposit (receives the cash-out)",
}


def live_stage_rows(by_role: dict) -> list[dict]:
    """Per-stage detection table rows from the monitor's ``metrics.by_role``."""
    rows = []
    for role, d in sorted(by_role.items(), key=lambda kv: STAGE_LABELS.get(kv[0], "9" + kv[0])):
        total, flagged = int(d.get("total", 0)), int(d.get("flagged", 0))
        rows.append({"stage": STAGE_LABELS.get(role, role.replace("_", " ")),
                     "addresses": total, "flagged": flagged,
                     "caught": flagged / total if total else None,
                     "counts as attacker": "yes" if d.get("illicit", True) else "no"})
    return rows


def _live_by_stage(st, metrics: dict) -> None:
    """Which laundering stages the monitor catches (needs metrics.by_role)."""
    import pandas as pd

    st.subheader("Detection by laundering stage")
    by_role = metrics.get("by_role")
    if not by_role:
        missed = metrics.get("missed_roles") or []
        st.caption("Per-stage counts appear once the monitor has scored a block (start the "
                   "demo with the start script)."
                   + (f" Missed so far: {', '.join(missed)}." if missed else ""))
        return
    st.dataframe(pd.DataFrame(live_stage_rows(by_role)), hide_index=True,
                 use_container_width=True, column_config={
                     "caught": st.column_config.ProgressColumn(
                         "caught", min_value=0.0, max_value=1.0, format="%.2f",
                         help="Share of this stage's addresses that were flagged"),
                     "counts as attacker": st.column_config.TextColumn(
                         help="Exchange deposits receive the cash-out but belong to the exchange, "
                              "so flagging them would be a false alarm")})
    st.caption("Checked against the simulator's answer key: which steps of the laundering "
               "campaign the monitor flags, and which slip through.")


def _live_dataset_downloads(st) -> None:
    """The live run as a labelled dataset (generated by the simulator)."""
    files = [("Addresses (labelled)", f"{LIVE}/dataset_addresses.csv",
              "one row per address: role in the simulated campaign, illicit 0/1, CTI-listed, "
              "flagged, risk score"),
             ("Payments", f"{LIVE}/dataset_payments.csv",
              "one row per payment between two addresses (BTC, transaction id)")]
    present = [f for f in files if os.path.exists(f[1])]
    st.subheader("Generated dataset")
    if not present:
        st.caption("The updated monitor exports the whole run as a labelled dataset "
                   "(`artifacts/live/dataset_*.csv`); restart the live stack to create it.")
        return
    st.caption("Everything on this chain, labelled with the simulator's ground truth: a "
               "reusable synthetic Bitcoin laundering dataset.")
    cols = st.columns(len(present))
    for col, (label, path, desc) in zip(cols, present):
        with open(path, "rb") as fh:
            data = fh.read()
        n = max(0, data.count(b"\n") - 1)
        col.download_button(f"{label} · {n:,} rows", data, file_name=os.path.basename(path),
                            key=f"live_ds_{os.path.basename(path)}", use_container_width=True)
        col.caption(desc)


def _live_alert_label(alerts: list[dict], addr: str) -> str:
    a = next(x for x in alerts if x["address"] == addr)
    return f"{addr}  ·  risk {a['max_score']:.2f}  ·  {a.get('attribution') or 'unattributed'}"


def live_chain() -> None:
    """Real-time view of the regtest chain: alerts, attribution, flow (docs/LIVE_DEMO.md)."""
    st = _st()
    st.header("Live chain · Bitcoin regtest")
    st.caption("A local Bitcoin Core node in regtest mode. Traffic, the ransomware campaign "
               "and its CTI feed entry are **simulated**; no real funds. The monitor scores "
               "every new block as it arrives - this page only reads its output.")
    state0 = _load_json(f"{LIVE}/state.json")
    if state0 is None:
        st.warning("Stage unavailable: the live monitor has not written "
                   "`artifacts/live/state.json` yet. Start everything with:")
        st.code("powershell -ExecutionPolicy Bypass -File scripts\\docker.ps1 start",
                language="powershell")
        st.caption("A freshly started (or reset) chain needs about 30 seconds before the first "
                   "block is scored. Status and logs are on the Demo control page.")
        return

    with st.expander("How to read this page", icon=":material/help:"):
        st.markdown(HOW_LIVE)
    age0 = staleness_s(state0.get("updated"))
    offline = age0 is not None and age0 > LIVE_STALE_S
    t1, t2 = st.columns([3, 1])
    auto = t1.toggle("Auto-refresh every 3 s", value=not offline, key="live_auto",
                     help="Pause to scroll and read; resume to follow new blocks. Off by default "
                          "while the monitor is offline.")
    with t2:
        _attack_button(st, _load_json(f"{LIVE}/simulator.json"), key="live_attack")

    def _live() -> None:
        import pandas as pd

        d = load_live()
        s, alerts, sim = d["state"] or {}, d["alerts"], d["sim"] or {}
        m = s.get("metrics", {})
        explorer = (s.get("explorer_url") or "").rstrip("/")

        age = staleness_s(s.get("updated"))
        if age is not None and age > LIVE_STALE_S:
            st.warning(
                f"**Monitor offline**: no new block for {_ago(age)} (last block "
                f"{s.get('height', '?')}). Showing the last saved state. Start everything "
                "with the start script; status and logs are on Demo control.",
                icon=":material/cloud_off:")
        summ = live_summary(s)
        if summ:
            st.info(summ, icon=":material/lightbulb:")
        c = st.columns(6)
        c[0].metric("Block height", s.get("height"),
                    help="Number of blocks on the chain; a new one arrives every few seconds.")
        c[1].metric("Addresses", f"{s.get('addresses', 0):,}",
                    help="Bitcoin addresses the monitor has seen so far.")
        c[2].metric("Transactions", f"{s.get('transactions', 0):,}",
                    help="Transactions the monitor has read so far.")
        c[3].metric("Alerts", s.get("alerts", 0),
                    help=f"Addresses whose risk score reached {s.get('threshold', 0.5)}.")
        c[4].metric("Precision", "-" if m.get("precision") is None else _share(m["precision"]),
                    delta=None if m.get("recall") is None else f"recall {_share(m['recall'])}",
                    delta_color="off",
                    help="Checked against the simulator's answer key. Precision = share of alerts "
                         "that really are attacker addresses (1.00 = no false alarms). Recall = "
                         "share of attacker addresses caught (1.00 = none missed).")
        c[5].metric("Block latency (ms)", f"{s.get('mean_block_latency_ms') or 0:.1f}",
                    help=f"Average time to read and score one block; slowest "
                         f"{s.get('max_block_latency_ms')} ms. Budget 2000 ms"
                         f"{' - DEGRADED' if s.get('degraded') else ''}.")
        camp = sim.get("campaign")
        if camp:
            st.error(f"Campaign in progress: **{camp['id']}** - stage **{camp['stage']}**"
                     + (f" (hop {camp['hop']})" if camp["stage"] == "peel" else "")
                     + (f": {CAMPAIGN_STAGES[camp['stage']]}." if camp["stage"] in CAMPAIGN_STAGES
                        else ""),
                     icon=":material/warning:")
        st.caption(f"Monitor updated {s.get('updated', '?')} · detector `{s.get('detector')}` · "
                   f"threshold {s.get('threshold')} · window {s.get('window_blocks')} blocks · "
                   f"{s.get('listed', 0)} CTI-listed address(es) · mean blocks-to-detect "
                   f"{m.get('mean_blocks_to_detect', '-')}")

        # stacked (not side by side): the alerts table needs the full width
        left, right = st.container(), st.container()
        with left:
            st.subheader("Alerts")
            if not alerts:
                st.info("No alerts yet. Press **Start attack** (top right) to run a "
                        "simulated laundering campaign.")
            else:
                df = pd.DataFrame([{
                    "address": f"{a['address'][:12]}…{a['address'][-6:]}", "risk": a["max_score"],
                    "attribution": a.get("attribution") or (
                        f"linked to {a['linked_to'].get('family')} (fund flow)"
                        if (a.get("linked_to") or {}).get("family") else "unattributed"),
                    "link to CTI": (f"{a['linked_to']['hops']} hop(s) from {a['linked_to']['family']}"
                                    if a.get("linked_to") else "-"),
                    "ATT&CK": ", ".join(a.get("attack_techniques") or []) or "-",
                    "ground truth": a.get("role") or "not attacker",
                    "alert @ block": a["first_alert_height"],
                } for a in alerts])
                if len(alerts) < (s.get("alerts") or 0):
                    st.caption(f"Showing the {len(alerts)} riskiest of {s['alerts']} alerts.")
                col = st.column_config.TextColumn
                st.dataframe(df, hide_index=True, use_container_width=True, height=300,
                             column_config={
                                 "risk": st.column_config.ProgressColumn(
                                     "risk", min_value=0.0, max_value=1.0, format="%.2f",
                                     help="Risk score 0 to 1; flagged at 0.5 or more"),
                                 "attribution": col(help="Criminal group named by the CTI feed; "
                                                         "'linked to … (fund flow)' = no feed hit, "
                                                         "but the money traces back to that group"),
                                 "link to CTI": col(help="Hops between this address and the "
                                                         "CTI-listed ransom address"),
                                 "ATT&CK": col(help="MITRE ATT&CK techniques linked to the group"),
                                 "ground truth": col(help="Real role in the simulated attack "
                                                          "(the answer key)"),
                                 "alert @ block": st.column_config.NumberColumn(
                                     help="Block at which it was first flagged", format="%d"),
                             })
        with right:
            st.subheader("Chain activity")
            st.caption(":red[●] part of the simulated attack · :gray[●] normal traffic")
            ev = sim.get("events", [])[:14]
            if not ev:
                st.caption("Simulator has not reported yet.")
            else:
                with st.container(height=300, border=True):   # scrolls instead of growing
                    for e in ev:
                        tx = e["txids"][0] if e.get("txids") else None
                        link = ((f" · [tx]({explorer}/tx/{tx})" if explorer
                                 else f" · `{tx[:10]}…`") if tx else "")
                        icon = ":red[●]" if e.get("illicit") else ":gray[●]"
                        st.markdown(f"{icon} `{e['time']}` {e['text']}{link}")

        if not alerts:
            return
        st.subheader("Investigate an alert")
        addrs = [a["address"] for a in alerts]
        pick = st.selectbox("Alert", addrs, key="live_pick",
                            format_func=lambda x: _live_alert_label(alerts, x))
        a = next(x for x in alerts if x["address"] == pick)
        c1, c2 = st.columns([2, 3])
        with c1:
            st.markdown(f"**Verdict:** {a.get('verdict')} · risk **{a['max_score']:.3f}**")
            lt0 = a.get("linked_to") or {}
            st.markdown(f"**Attribution:** {a.get('attribution') or 'unattributed (no feed hit)'}"
                        + (f" · linked by fund flow to **{lt0['family']}**"
                           if not a.get("attribution") and lt0.get("family") else ""))
            if a.get("linked_to"):
                lt = a["linked_to"]
                st.markdown(f"**Fund flow:** {lt['hops']} hop(s) downstream of "
                            f"**{lt.get('family') or 'a CTI-listed address'}**")
                st.caption(" → ".join(p[:10] + "…" for p in lt["path"]))
            st.markdown("**ATT&CK:** " + (", ".join(
                f"[{t}](https://attack.mitre.org/techniques/{t}/)"
                for t in a.get("attack_techniques") or []) or "none mapped"))
            st.markdown(f"**STIX bundle:** `{a.get('stix_id') or 'n/a (unattributed)'}`")
            txs = a.get("txids") or []
            if txs:
                st.markdown("**Transactions:** " + " · ".join(
                    (f"[{t[:10]}…]({explorer}/tx/{t})" if explorer else f"`{t[:16]}…`")
                    for t in txs[-4:]))
        with c2:
            ex = pd.DataFrame(a.get("explanation") or [])
            if not ex.empty:
                from bfp.chain.detector import BIAS

                ex["reason"] = [RULE_LABELS.get(r, r) for r in ex["rule"]]
                total = float(ex["contribution"].sum())
                import altair as alt

                st.markdown("**Why it was flagged**")
                chart = alt.Chart(ex).mark_bar(color="#f79009").encode(
                    x=alt.X("contribution:Q", title="Points added to suspicion"),
                    y=alt.Y("reason:N", sort="-x", title=None, axis=alt.Axis(labelLimit=260)),
                    tooltip=["reason", "why", alt.Tooltip("contribution:Q", format=".2f")])
                st.altair_chart(chart.properties(height=40 + 30 * len(ex)),
                                use_container_width=True)
                st.caption(f"Every address starts at {BIAS:g} and needs more than {-BIAS:g} "
                           f"points to be flagged. This one scored **{total:.2f} points** "
                           f"→ {BIAS:g} + {total:.2f} = {BIAS + total:+.2f} → risk "
                           f"**{a.get('score', a['max_score']):.3f}**.")
                with st.popover("What each reason means"):
                    for lab, why in zip(ex["reason"], ex["why"]):
                        st.markdown(f"**{lab}**: {why}")
        with st.expander("Forensic report"):
            st.markdown(a.get("report_md", ""))
            st.download_button("Download report (.md)", a.get("report_md", "").encode(),
                               file_name=f"live_report_{pick[:12]}.md", key="live_dl_md")
        st.subheader("Fund-flow graph around alerts")
        scope = st.segmented_control(
            "Show", ["1 hop", "2 hops", "3 hops", "4 hops", "All alerts"], default="3 hops",
            key="live_graph_scope",
            help="How far from the picked alert to draw, counted in payments. "
                 "'All alerts' draws every alert at once (smaller).") or "3 hops"
        only = None if scope == "All alerts" else live_neighbourhood(
            d["graph"], pick, int(scope.split()[0]))
        st.caption(":red[■] on the CTI feed (ransom address) · :orange[■] flagged, with its risk "
                   "· :gray[■] other address · arrows = payments in BTC · \"N hop(s)\" = "
                   "distance from the listed address · blue border = the alert picked above")
        if only is not None and len(only) <= 1:
            st.info("The picked alert has no payments to or from other drawn addresses; "
                    "choose more hops or 'All alerts'.")
        else:
            st.graphviz_chart(live_graph_dot(d["graph"], selected=pick, only=only),
                              use_container_width=True)

        tl = pd.DataFrame(d["timeline"])
        if not tl.empty:
            st.subheader("Per-block monitoring")
            t1, t2 = st.columns(2)
            t1.caption("New alerts per block: spikes line up with campaign stages")
            t1.bar_chart(tl.set_index("height")[["new_alerts"]], height=180, color="#e5534b",
                         x_label="Block", y_label="New alerts")
            t2.caption("Time to read + score each block (ms). The budget is 2,000 ms, so even "
                       "the spikes here use only a small fraction of it.")
            t2.line_chart(tl.set_index("height")[["latency_ms"]], height=180,
                          x_label="Block", y_label="Milliseconds")
        _live_by_stage(st, m)
        _live_dataset_downloads(st)
        if d["stix"]:
            st.download_button("Download live STIX 2.1 bundle",
                               json.dumps(d["stix"], indent=2).encode(),
                               file_name="live_stix.json", key="live_dl_stix")

    _live()
    if auto:  # keeps polling while offline if switched on, so it resumes by itself
        # plain timed rerun (not st.fragment(run_every)): avoids a "Page not found"
        # toast seen with fragment reruns under st.navigation url paths
        import time
        time.sleep(3)
        st.rerun()


# --------------------------------------------------------------------------- #
# demo control: status + logs + Start attack + Reset (reads artifacts/ops/,
# written by the ops agent; buttons only drop request files, never run Docker)
# --------------------------------------------------------------------------- #
OPS = f"{ARTIFACTS}/ops"
OPS_STALE_S = 20          # ops agent writes every 2 s
HEARTBEAT_STALE_S = 30    # simulator / monitor write every block (5 s)

#: compose service -> (display name, what it does), in display order
SERVICES = {
    "demo": ("Batch demo", "Elliptic pipeline: detect, attribute, explain, report (runs once)"),
    "dashboard": ("Dashboard", "this web app"),
    "ops": ("Ops agent", "status, logs and the Reset action"),
    "bitcoind": ("Bitcoin node", "local regtest chain"),
    "simulator": ("Simulator", "normal traffic + laundering campaigns"),
    "monitor": ("Monitor", "scores every new block"),
    "explorer": ("Block explorer", "optional, http://localhost:3002"),
}


def parse_containers(text: str) -> list[dict]:
    """The ops agent's containers.jsonl (one JSON object per line)."""
    out = []
    for line in (text or "").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            out.append(json.loads(line))
        except ValueError:
            continue
    return out


def load_ops(root: str = OPS) -> dict:
    """Everything the ops agent wrote ({} parts when absent)."""
    text = ""
    p = os.path.join(root, "containers.jsonl")
    if os.path.exists(p):
        with open(p, encoding="utf-8") as fh:
            text = fh.read()
    logs = {}
    for f in sorted(glob.glob(os.path.join(root, "logs", "*.log"))):
        with open(f, encoding="utf-8", errors="replace") as fh:
            logs[os.path.splitext(os.path.basename(f))[0]] = fh.read()
    return {"containers": parse_containers(text), "logs": logs,
            "agent": _load_json(os.path.join(root, "agent.json")),
            "last_action": _load_json(os.path.join(root, "last_action.json"))}


def batch_demo_status(containers: list[dict]) -> tuple[str, str]:
    """('running' | 'done' | 'failed' | 'not started', detail) for the demo service."""
    c = next((c for c in containers if c.get("service") == "demo"), None)
    if c is None:
        return "not started", "no batch demo container"
    status = str(c.get("status", ""))
    if c.get("state") == "running":
        return "running", status
    if status.startswith("Exited (0)"):
        return "done", status
    if status.startswith("Exited"):
        return "failed", status
    return str(c.get("state") or "unknown"), status


def component_rows(containers: list[dict], live_state: dict | None, sim: dict | None,
                   now=None) -> list[dict]:
    """Status table: one row per service, with block-level heartbeats for the live chain."""
    by_svc = {c.get("service"): c for c in containers}
    beats = {"simulator": ((sim or {}).get("updated"), (sim or {}).get("height")),
             "monitor": ((live_state or {}).get("updated"), (live_state or {}).get("height"))}
    rows = []
    for svc, (name, what) in SERVICES.items():
        c = by_svc.get(svc)
        if c is None and svc == "explorer":
            continue                       # optional: only listed when it exists
        state = (c or {}).get("state") or "not created"
        detail = (c or {}).get("status") or "-"
        beat = "-"
        if svc in beats:
            ts, height = beats[svc]
            age = staleness_s(ts, now)
            if age is not None:
                beat = f"block {height} · {_ago(age)} ago" + (" (stale)" if age > HEARTBEAT_STALE_S
                                                              else "")
        if svc == "demo":
            st_, _ = batch_demo_status(containers)
            state = {"done": "finished", "failed": "failed"}.get(st_, state)
        rows.append({"component": name, "role": what, "state": state, "docker status": detail,
                     "last activity": beat})
    return rows


def _write_request(path: str) -> tuple[bool, str]:
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write("requested\n")
        return True, ""
    except OSError as exc:
        return False, (f"{exc.strerror or exc}. The dashboard needs the request folder "
                       "mounted read-write; start everything with the start script.")


def request_attack(live_dir: str | None = None) -> tuple[bool, str]:
    """Ask the simulator for a laundering campaign (it polls this control file)."""
    return _write_request(os.path.join(live_dir or LIVE, "control", "attack"))


def request_reset(ops_dir: str = OPS) -> tuple[bool, str]:
    """Ask the ops agent to remove the live-chain containers + the chain volume."""
    return _write_request(os.path.join(ops_dir, "request", "reset"))


def _sim_online(sim: dict | None) -> bool:
    age = staleness_s((sim or {}).get("updated"))
    return age is not None and age <= HEARTBEAT_STALE_S


def _attack_button(st, sim: dict | None, key: str) -> None:
    """'Start attack' button: enabled while the simulator is producing blocks."""
    online = _sim_online(sim)
    camp = (sim or {}).get("campaign")
    pending = os.path.exists(os.path.join(LIVE, "control", "attack"))
    label = ("Campaign running" if camp else "Attack requested…" if pending
             else "Start attack")
    help_ = ("Starts a simulated ransomware laundering campaign on the next block "
             "(ransom → peel chain → mules → sweep → exchange)." if online else
             "The simulator is not running: start everything with the start script.")
    if st.button(label, key=key, type="primary", icon=":material/bolt:",
                 disabled=not online or bool(camp) or pending, help=help_):
        ok, err = request_attack()
        if ok:
            st.toast("Campaign requested: it starts on the next block (~5 s).",
                     icon=":material/bolt:")
        else:
            st.error(f"Could not request the attack: {err}")


HOW_CONTROL = """
Everything the start script launched, in one place.

- **Start attack**: the simulator begins a ransomware laundering campaign on the next block. Watch
  it on the *Live chain* page: ransom payment → peel chain → mules → sweep → exchange.
- **Components**: each container's state. *Last activity* shows the latest block the simulator and
  monitor handled; if it goes stale, that part has stopped.
- **Batch demo**: the Elliptic pipeline runs once in the background after start (about 5 minutes).
  The batch pages show the previous run's results until it finishes.
- **Logs**: the last lines each component printed, refreshed every few seconds.
- **Reset live chain**: deletes the local Bitcoin chain and everything the live demo produced, and
  removes the chain's containers. The dashboard and batch results stay. The next start begins a
  brand-new chain. Use it between rehearsals.
"""


def demo_control() -> None:
    """Status, logs and controls for the whole demo stack."""
    st = _st()
    st.header("Demo control")
    st.caption("Start and stop everything with `scripts\\docker.ps1 start|stop` (WSL/macOS: "
               "`scripts/docker.sh`). Everything else happens here.")
    with st.expander("How to read this page", icon=":material/help:"):
        st.markdown(HOW_CONTROL)
    auto = st.toggle("Auto-refresh every 3 s", value=True, key="ctl_auto",
                     help="Pause to read the logs without the page updating.")

    import pandas as pd

    ops = load_ops()
    sim = _load_json(f"{LIVE}/simulator.json")
    live_state = _load_json(f"{LIVE}/state.json")
    agent_age = staleness_s((ops.get("agent") or {}).get("updated"))
    agent_ok = agent_age is not None and agent_age <= OPS_STALE_S
    if not agent_ok:
        st.warning("**Ops agent not running**: container status, logs and Reset are unavailable. "
                   "Start everything with the start script."
                   + (f" (last report {_ago(agent_age)} ago)" if agent_age is not None else ""),
                   icon=":material/cloud_off:")

    # ---- controls ------------------------------------------------------------
    st.subheader("Controls")
    c1, c2 = st.columns([1, 2])
    with c1:
        _attack_button(st, sim, key="ctl_attack")
        camp = (sim or {}).get("campaign")
        if camp:
            st.caption(f"Campaign **{camp.get('id')}** at stage **{camp.get('stage')}**.")
        live_page = _page_ref("Live chain")
        if live_page is not None:
            st.page_link(live_page, label="Watch it on the Live chain page",
                         icon=":material/currency_bitcoin:")
    with c2:
        with st.popover("Reset live chain", icon=":material/restart_alt:",
                        disabled=not agent_ok, use_container_width=True):
            st.markdown("Deletes the local regtest chain, its containers and every live-demo "
                        "output (alerts, ground truth, datasets). The dashboard and batch results "
                        "stay. **The next start begins a fresh chain.**")
            sure = st.checkbox("I understand the chain will be deleted", key="ctl_reset_sure")
            if st.button("Delete chain and reset", type="primary", disabled=not sure,
                         key="ctl_reset"):
                ok, err = request_reset()
                if ok:
                    st.toast("Reset requested: the ops agent is removing the chain.",
                             icon=":material/restart_alt:")
                else:
                    st.error(f"Could not request the reset: {err}")
        la = ops.get("last_action")
        if la:
            age = staleness_s(la.get("at"))
            msg = (f"Last action: **{la.get('action')}** {la.get('status')} "
                   f"({_ago(age) + ' ago' if age is not None else la.get('at')}): "
                   f"{la.get('detail')}")
            (st.success if la.get("status") == "done" else st.info)(msg)

    # ---- components ------------------------------------------------------------
    st.subheader("Components")
    rows = component_rows(ops["containers"], live_state, sim)
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True,
                 column_config={"state": st.column_config.TextColumn(
                     help="running / finished / failed / exited / not created")})

    status, detail = batch_demo_status(ops["containers"])
    summary = load_summary() or {}
    if status == "running":
        st.info(f"**Batch demo running** ({detail}). The batch pages show the previous run until "
                "it finishes (about 5 minutes).", icon=":material/hourglass_top:")
    elif status == "done":
        st.success(f"**Batch demo finished** ({detail}): {summary.get('flagged_reports', '?')} "
                   "forensic reports written.", icon=":material/check_circle:")
    elif status == "failed":
        st.error(f"**Batch demo failed** ({detail}). See its log below.",
                 icon=":material/error:")

    # ---- logs ------------------------------------------------------------------
    st.subheader("Logs")
    if not ops["logs"]:
        st.caption("No logs yet: the ops agent writes them every 2 seconds once it is running.")
    else:
        order = [s for s in SERVICES if s in ops["logs"]] + \
                [s for s in ops["logs"] if s not in SERVICES]
        default = "monitor" if "monitor" in order else order[0]
        pick = st.segmented_control(
            "Component", order, default=default, key="ctl_log_pick",
            format_func=lambda s: SERVICES.get(s, (s,))[0]) or default
        lines = ops["logs"].get(pick, "").splitlines()
        st.code("\n".join(lines[-80:]) or "(no output yet)", language=None)
        st.caption(f"Last {min(80, len(lines))} of the {len(lines)} most recent lines from "
                   f"`docker logs {pick}`.")
        st.download_button("Download this log", ops["logs"].get(pick, "").encode(),
                           file_name=f"{pick}.log", key="ctl_log_dl")

    if auto:
        import time
        time.sleep(3)
        st.rerun()
