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
    colours = {1: "#e5534b", 0: "#57ab5a", -1: "#768390"}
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
    return MODEL_NAMES.get(mid, mid.replace("_", " ").title())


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
        bid, best = max(results.items(), key=lambda kv: kv[1].get("auprc", 0.0))
        op = _best_operating_point(best)
        if op and op[2] is not None and op[3] is not None:
            t, _, p, r = op
            parts.append(f"The best detector, **{_name(bid)}**, was tested on later transactions "
                         f"it never saw. Flagging its top {100 - float(t):g}% most suspicious "
                         f"transactions, it catches **{r:.0%} of the illicit ones**, and "
                         f"**{p:.0%} of its alerts are correct**.")
    if summary:
        parts.append(f"{summary.get('flagged_reports', 0)} flagged transactions got a full "
                     f"forensic report; {summary.get('attributed', 0)} of them matched a known "
                     "criminal group on a threat-intelligence feed.")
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
- **Best AUPRC**: overall quality of the strongest detector, 0 to 1, higher is better.
- **Its best illicit F1**: that detector's best balance of catching crime vs avoiding false alarms.
- **Flagged entities**: how many flagged transactions got a full forensic report.
- **Attributed / unattributed**: of those, how many were matched to a named group on a threat feed.

**Bar chart.** Each bar is one time step (a two-week snapshot); its height is the number of
illicit transactions in it. Models learn from the early steps and are tested on the later ones.
The drop near the end follows a dark-market shutdown around step 43, which makes the test harder.
"""

HOW_MODELS = """
**What is compared.** Five detectors, all trained on time steps 1-29 and tested on 35-49.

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
a flat line far below 2,000 ms means the pipeline keeps up comfortably.
"""

HOW_ENTITY = """
Pick a flagged transaction from the list (riskiest first). The page follows it through the whole
pipeline: **detect → attribute → explain**.

- **Risk score**: the detector's suspicion, 0 to 1. **Verdict**: ILLICIT once it is flagged.
- **Time step**: which two-week snapshot it belongs to.
- **Explanation fidelity**: how well the small explanation graph (next page) reproduces the score
  on its own. Close to 1 = the explanation is trustworthy.
- **Attribution**: green = matched to a named group through a threat feed; blue = no match, so it
  is only grouped with wallets that behave alike.
- **MITRE ATT&CK**: attacker techniques linked to that group.
- **STIX bundle**: ID of the shareable threat-intel record made for it (see Downloads).
- **Fund flow**: transaction IDs linking it to known-illicit or feed-listed transactions, read left
  to right as money moving. Empty = no such link within the hop limit.
"""

HOW_FLOW = """
This picture answers **"why did the model flag this transaction?"**

- Each circle is a transaction (labelled with its ID): red = known illicit, green = known licit,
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
- *MMD*, *W1*: two distances between real and fake feature distributions. Lower is better; a tick
  means it is under the pass threshold.
- *Degree / Clustering pass*: for generators that also create links, whether the fake graph has a
  realistic shape. Blank = the generator only makes rows, no links.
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
group named by the CTI feed; *link to CTI* = how many hops the money is from the listed ransom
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
        best_id, best = max(results.items(), key=lambda kv: kv[1].get("auprc", 0.0))
        c[0].metric(f"Best AUPRC · {_name(best_id)}", f"{best.get('auprc', 0):.4f}",
                    help="Overall detection quality across every threshold on unseen test data. "
                         "1.0 is perfect; random guessing scores about the illicit share (~0.07).")
        f1 = best.get("f1") or {}
        c[1].metric("Its best illicit F1", f"{max(f1.values()):.4f}" if f1 else "-",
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

    bid, best = max(results.items(), key=lambda kv: kv[1].get("auprc", 0.0))
    op = _best_operating_point(best)
    pub = next((r.get("published") for r in results.values() if r.get("published")), {}) or {}
    msg = f"**{_name(bid)}** is the strongest detector (AUPRC {best.get('auprc', 0):.2f})."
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
            "Model": _name(mid) + (" (unsupervised)" if mid in UNSUPERVISED else ""),
            "AUPRC": r.get("auprc", 0.0),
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
    df = pd.DataFrame(rows).sort_values("AUPRC", ascending=False)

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

    st.dataframe(df, hide_index=True, use_container_width=True, column_config={
        "AUPRC": st.column_config.NumberColumn(format="%.4f"),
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
    r = _entity_picker(st, shown, key="ent_pick")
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

    st.subheader("Attribution")
    if r.get("actor"):
        st.success(f"Actor: **{r['actor']}**")
    else:
        st.info("Unattributed: no threat-feed match; clustered by behaviour only.")
    techs = r.get("attack_techniques") or []
    st.markdown("**MITRE ATT&CK:** " + (", ".join(f"`{t}`" for t in techs) if techs
                                         else "_none mapped_"))
    if r.get("wallets"):
        st.markdown("**Wallet:** " + ", ".join(f"`{w}`" for w in r["wallets"]))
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
    st.caption("🔴 illicit · 🟢 licit · ⚪ unknown label · gold ring = selected entity · "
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
                f"AUPRC** ({bm}).")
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
            "Method": m.get("method"),
            "C2ST AUC": f.get("c2st_auc"),
            "MMD": f.get("mmd"), "MMD pass": _ok(f.get("mmd_pass")),
            "W1": f.get("w1"), "W1 pass": _ok(f.get("w1_pass")),
            "Degree pass": _ok(s["degree"].get("w1_pass")) if s else None,
            "Clustering pass": _ok(s["clustering"].get("w1_pass")) if s else None,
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
        "MMD pass": st.column_config.CheckboxColumn(help="MMD under the pass threshold"),
        "W1 pass": st.column_config.CheckboxColumn(help="W1 under the pass threshold"),
        "Δ val AUPRC": num(format="%+.4f", help="Change vs baseline when the synthetic "
                           "data is added to training"),
        "Fit (s)": num(format="%.1f"),
        "Degree pass": st.column_config.CheckboxColumn(help="Blank = tabular generator, no edges"),
        "Clustering pass": st.column_config.CheckboxColumn(help="Blank = tabular generator, no edges"),
    })

    dig = next((m for m in rep.get("methods", []) if m.get("subgraph_quality")), None)
    if dig:
        q = dig["subgraph_quality"]
        st.subheader(f"{dig['method']} subgraph quality")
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
    if _load_json(f"{LIVE}/state.json") is None:
        st.warning("Stage unavailable: the live monitor has not written "
                   "`artifacts/live/state.json`. Start the live stack:")
        st.code("docker compose --profile live up -d --build\n"
                "docker compose exec simulator python scripts/chain_ctl.py attack", language="bash")
        return

    with st.expander("How to read this page", icon=":material/help:"):
        st.markdown(HOW_LIVE)
    auto = st.toggle("Auto-refresh every 3 s", value=True, key="live_auto",
                     help="Pause to scroll and read; resume to follow new blocks.")

    def _live() -> None:
        import pandas as pd

        d = load_live()
        s, alerts, sim = d["state"] or {}, d["alerts"], d["sim"] or {}
        m = s.get("metrics", {})
        explorer = (s.get("explorer_url") or "").rstrip("/")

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
        c[4].metric("Precision", "-" if m.get("precision") is None else f"{m['precision']:.2f}",
                    delta=None if m.get("recall") is None else f"recall {m['recall']:.2f}",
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

        left, right = st.columns([3, 2])
        with left:
            st.subheader("Alerts")
            if not alerts:
                st.info("No alerts yet. Trigger a campaign: "
                        "`docker compose exec simulator python scripts/chain_ctl.py attack`")
            else:
                df = pd.DataFrame([{
                    "address": f"{a['address'][:12]}…{a['address'][-6:]}", "risk": a["max_score"],
                    "attribution": a.get("attribution") or "unattributed",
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
                                 "attribution": col(help="Criminal group named by the CTI feed"),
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
            for e in ev:
                tx = e["txids"][0] if e.get("txids") else None
                link = (f" · [tx]({explorer}/tx/{tx})" if explorer else f" · `{tx[:10]}…`") if tx else ""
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
            st.markdown(f"**Attribution:** {a.get('attribution') or 'unattributed (no feed hit)'}")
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
        if d["stix"]:
            st.download_button("Download live STIX 2.1 bundle",
                               json.dumps(d["stix"], indent=2).encode(),
                               file_name="live_stix.json", key="live_dl_stix")

    _live()
    if auto:
        # plain timed rerun (not st.fragment(run_every)): avoids a "Page not found"
        # toast seen with fragment reruns under st.navigation url paths
        import time
        time.sleep(3)
        st.rerun()
