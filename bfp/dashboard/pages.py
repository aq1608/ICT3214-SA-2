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
        c[0].metric("Illicit nodes", f"{lc['illicit']:,}" if "illicit" in lc else "-")
        c[1].metric("Licit nodes", f"{lc['licit']:,}" if "licit" in lc else "-")
        c[2].metric("Unknown nodes", f"{lc['unknown']:,}" if "unknown" in lc else "-")
        c[3].metric("Illicit : licit", imb)

    c = st.columns(4)
    if results:
        best_id, best = max(results.items(), key=lambda kv: kv[1].get("auprc", 0.0))
        c[0].metric(f"Best AUPRC · {_name(best_id)}", f"{best.get('auprc', 0):.4f}",
                    help="Area under the precision-recall curve, illicit class, test split")
        f1 = best.get("f1") or {}
        c[1].metric("Its best illicit F1", f"{max(f1.values()):.4f}" if f1 else "-",
                    help=f"Detectors compared: {len(results)}")
    if summary:
        c[2].metric("Flagged entities", summary.get("flagged_reports", "-"))
        c[3].metric("Attributed / unattributed",
                    f"{summary.get('attributed', 0)} / {summary.get('unattributed', 0)}")

    if dr and dr.get("per_time_step"):
        import pandas as pd

        st.subheader("Illicit transactions per time step")
        df = pd.DataFrame(dr["per_time_step"]).set_index("time_step")
        st.bar_chart(df[["illicit"]], color="#e5534b", height=260)
        split = (dr.get("split") or {}).get("rule")
        if split:
            st.caption(f"Split rule: {split}")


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
            format="%.0f", help="Score percentile used as the decision threshold"),
        "Precision": st.column_config.NumberColumn(format="%.3f"),
        "Recall": st.column_config.NumberColumn(format="%.3f"),
        "Throughput (nodes/s)": st.column_config.NumberColumn(format="%.0f"),
        "Latency (µs/node)": st.column_config.NumberColumn(format="%.2f"),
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

    c = st.columns(4)
    c[0].metric("Mean batch latency (ms)", f"{data.get('mean_latency_ms', 0):.2f}",
                help=f"Budget: {data.get('latency_budget_ms', 2000)} ms per batch")
    c[1].metric("Max batch latency (ms)", f"{data.get('max_latency_ms', 0):.2f}")
    c[2].metric("Throughput (events/s)", f"{data.get('throughput', 0):,.0f}")
    c[3].metric("Alerts raised", f"{data.get('total_alerts', 0):,}",
                help=f"Score ≥ {data.get('threshold', 0.5):.2f}")
    st.caption(f"Replay of the test split through a {data.get('window_size', '?')}-step "
               f"sliding window · {data.get('events', 0):,} events.")

    per = data.get("per_step")
    if per:
        df = pd.DataFrame(per).set_index("time_step")
        st.subheader("Alerts per time step")
        st.bar_chart(df[["alerts"]], color="#e5534b", height=240)
        st.subheader("Batch latency (ms)")
        st.line_chart(df[["latency_ms"]], height=200)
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

    c = st.columns(4)
    c[0].metric("Risk score", f"{r['risk_score']:.3f}")
    c[1].metric("Verdict", r["verdict"])
    c[2].metric("Time step", r.get("time_step") if r.get("time_step") is not None else "-")
    c[3].metric("Explanation fidelity", _f3(r.get("fidelity")),
                help=f"Explainer: {r.get('explainer') or 'unknown'}")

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
    paths = r.get("fund_flow_paths") or []
    if paths:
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
    r = _entity_picker(st, reports, key="flow_pick")
    expl = expl_all.get(str(r["node_id"]))

    c = st.columns(3)
    c[0].metric("Fidelity", _f3(r.get("fidelity")),
                help="How much of the prediction the explanation subgraph preserves")
    c[1].metric("Sparsity", _f3(r.get("sparsity")),
                help="Fraction of the neighbourhood removed by the explanation")
    c[2].metric("Subgraph nodes", len(r.get("explanation_subgraph") or []))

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
        "C2ST AUC": num(format="%.3f"), "MMD": num(format="%.3f"), "W1": num(format="%.3f"),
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
        c[0].metric("Validity", f"{q.get('validity', 0):.1%}")
        c[1].metric("Uniqueness", f"{q.get('uniqueness', 0):.1%}")
        c[2].metric("Novelty", f"{q.get('novelty', 0):.1%}")
        c[3].metric("Typology match", f"{q.get('typology_match', 0):.1%}")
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
