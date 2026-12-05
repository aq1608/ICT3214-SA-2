"""Entity investigation: one reported transaction, followed through detect -> attribute -> explain.

One page, three tabs for the selected transaction: the summary (score, why,
attribution, money trail), the explanation graph, and the report + downloads.
"""
from __future__ import annotations

import json
import os

from ..common import (
    ENTITY_KEY, REPORTS, _f3, _guide, _name, _page_ref, _st, entity_stix_bundle,
    explanation_dot, is_cti_linked, load, load_coverage, load_reports, load_results,
    load_summary,
)

HOW_ENTITY = """
Pick a transaction in the table (click a row; click a column header to sort). The page then
follows it through the whole pipeline: **detect → attribute → explain**.

**Which transactions are listed.** *Top alerts* are the detector's most suspicious transactions
in the test period. *CTI-linked* are transactions that send from or pay to an address on a
threat-intelligence feed; they are listed whatever their score, because they are where
attribution can be shown on real data. A CTI-linked transaction scored below the threshold is
honestly reported as LICIT: the feed lists the wallet, but this detector did not flag it.

**Summary tab**
- **Risk score**: the detector's suspicion, 0 to 1. **Verdict**: ILLICIT if it reaches the
  threshold. **Dataset label**: what Elliptic's own labels say, when it has one.
- **Why the detector scored it this way**: the input features that pushed its score up (red) or
  down (blue) the most.
- **Attribution**: green = a wallet of this transaction is on a threat feed, which names the
  group; blue = no match, so it is only grouped with wallets that behave alike.
- **MITRE ATT&CK**: attacker techniques linked to that group.
- **Fund flow**: transaction IDs linking it to known-illicit or feed-listed transactions, read
  left to right as money moving. Empty = no such link within the hop limit.

**Explanation graph tab** answers "why did the model score this transaction this way?"
- Each circle is a transaction: red = known illicit, blue = known licit, grey = never labelled.
  The gold-ringed circle is the one you picked; gold arrows are a traced fund-flow path.
- The explainer (SubgraphX) searched the neighbourhood for the **smallest group of transactions
  that still produces the same score**. That group is what is drawn.
- **Fidelity**: if the model saw only this group, how much of the original score is kept (close
  to 1 = the drawing captures the real reason). **Sparsity**: how much of the neighbourhood was
  cut away (higher = more focused).

**Report & downloads tab**: the written forensic report, and files to take away. STIX 2.1 is
the standard threat-intel format that platforms such as OpenCTI or MISP can import.
"""


def entity_rows(reports: list[dict]) -> list[dict]:
    """One table row per reported entity (Entity investigation table)."""
    return [{
        "node": r["node_id"],
        "risk": float(r.get("risk_score", 0.0)),
        "verdict": r.get("verdict") or "-",
        "reported because": "CTI-linked" if is_cti_linked(r) else "top alert",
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


def _addr_list(addrs: list[str], limit: int = 5, listed: set | None = None) -> str:
    """Addresses as code spans; CTI-listed ones are marked."""
    listed = listed or set()
    shown = ", ".join(f"`{a}`" + (" :red[(on a CTI feed)]" if a in listed else "")
                      for a in addrs[:limit])
    return shown + (f" … (+{len(addrs) - limit} more)" if len(addrs) > limit else "")


def _entity_table(st, reports: list[dict]) -> dict:
    """Sortable table of reported entities; clicking a row selects it (kept in session
    state and the ?entity= URL parameter, so a link to this page opens the same one)."""
    import pandas as pd

    ids = [r["node_id"] for r in reports]
    qp = st.query_params.get("entity")
    if qp and qp.isdigit() and int(qp) in ids and ENTITY_KEY not in st.session_state:
        st.session_state[ENTITY_KEY] = int(qp)
    event = st.dataframe(
        pd.DataFrame(entity_rows(reports)), hide_index=True, use_container_width=True,
        height=min(330, 38 + 35 * len(reports)), on_select="rerun",
        selection_mode="single-row", key="ent_table",
        column_config={
            "node": st.column_config.NumberColumn("transaction", format="%d",
                                                  help="Transaction id in the graph"),
            "risk": st.column_config.ProgressColumn("risk", min_value=0.0, max_value=1.0,
                                                    format="%.3f"),
            "verdict": st.column_config.TextColumn(
                help="ILLICIT = risk score at or above the detector's threshold"),
            "reported because": st.column_config.TextColumn(
                help="top alert = among the detector's most suspicious; CTI-linked = touches "
                     "an address on a threat feed (listed whatever its score)"),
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
    return next(r for r in reports if r["node_id"] == cur)


def _feature_reasons(st, r: dict) -> None:
    """Bar chart: which input features raised / lowered this entity's score."""
    feats = r.get("top_features") or []
    if not feats:
        return
    import altair as alt
    import pandas as pd

    st.markdown("**Why the detector scored it this way**")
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
               "typical (training-median) value. Elliptic anonymised these features: "
               "`Local_feature_*` describe the transaction itself, `Aggregate_feature_*` its "
               "neighbourhood. Any named ones (`total_BTC`, `fees` ...) are real quantities "
               "that Elliptic++ added.")


def _coverage_panel(st, summary: dict) -> None:
    """Why most top alerts are unattributed: the attribution coverage numbers."""
    cov = load_coverage()
    with st.expander("Why are so few top alerts attributed?", icon=":material/info:"):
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
            f"of them are on a feed. So most alerts stay *unattributed*: the pipeline groups "
            "them with wallets that behave alike instead of inventing an actor.")
        c = st.columns(4)
        c[0].metric("Feed wallets in graph", cov.get("feed_wallets_in_graph", 0))
        c[1].metric("Flagged + on a feed", cov.get("flagged_with_feed_hit", 0))
        c[2].metric("Named actors", cov.get("attributed_clusters", 0))
        c[3].metric("Actors with ATT&CK", cov.get("with_attack_technique", 0))
        for label, text, icon in (
                ("Threat feeds", "What the feeds contain and how they overlap this dataset",
                 ":material/rss_feed:"),
                ("Wallets & actors", "The named actors and their wallets",
                 ":material/account_balance_wallet:")):
            page = _page_ref(label)
            if page is not None:
                st.page_link(page, label=text, icon=icon)


def _plain_words(r: dict) -> str:
    paths = r.get("fund_flow_paths") or []
    thr = r.get("threshold")
    flagged = r.get("verdict") == "ILLICIT"
    s = (f"**In plain words:** transaction `{r['node_id']}` scored **{r['risk_score']:.2f}** out "
         f"of 1" + (f" (threshold {float(thr):.2f})" if thr is not None else "") + ", so the "
         f"detector's verdict is **{r['verdict']}**. ")
    if is_cti_linked(r):
        n = len(r.get("cti_wallets") or [])
        s += (f"It is listed here because {n or 'one'} of its addresses "
              f"{'are' if n > 1 else 'is'} on a threat-intelligence feed"
              + (f", which names **{r['actor']}**. " if r.get("actor") else ". ")
              + ("" if flagged else "The detector did **not** flag it: a feed listing and a "
                 "high behavioural risk score are different kinds of evidence. "))
    elif r.get("actor"):
        s += f"It was matched to **{r['actor']}** on a threat feed. "
    else:
        s += "No threat feed lists any of its addresses, so nobody can be named. "
    s += (f"Money links it to known-illicit activity through {len(paths)} traced path(s)."
          if paths else "No money trail to known-illicit activity was found within the hop limit.")
    return s


_LABELS = {1: "illicit", 0: "licit", -1: "not labelled"}


def _summary_tab(st, r: dict, summary: dict) -> None:
    c = st.columns(4)
    c[0].metric("Risk score", f"{r['risk_score']:.3f}",
                help="Detector's suspicion, 0 to 1. Higher = more suspicious.")
    c[1].metric("Verdict", r["verdict"],
                help="ILLICIT = the risk score reached the detector's threshold.")
    c[2].metric("Dataset label", _LABELS.get(r.get("label"), "-"),
                help="Elliptic's own label for this transaction, where it has one. "
                     f"Split: {r.get('split') or 'unknown'}.")
    c[3].metric("Time step", r.get("time_step") if r.get("time_step") is not None else "-",
                help="Which two-week snapshot of the dataset it belongs to.")
    left, right = st.columns([3, 2], gap="large")
    with left:
        _feature_reasons(st, r)
    with right:
        st.markdown("**Attribution**")
        if r.get("actor"):
            st.success(f"Actor: **{r['actor']}**")
        else:
            st.info("Unattributed: no threat-feed match; clustered by behaviour only.")
        techs = r.get("attack_techniques") or []
        st.markdown("**MITRE ATT&CK:** " + (", ".join(
            f"[{t}](https://attack.mitre.org/techniques/{t}/)" for t in techs) if techs
            else "_none mapped_"))
        listed = set(r.get("cti_wallets") or [])
        if r.get("wallets_in") or r.get("wallets_out"):
            if r.get("wallets_in"):
                st.markdown("**Sent from:** " + _addr_list(r["wallets_in"], listed=listed))
            if r.get("wallets_out"):
                st.markdown("**Paid to:** " + _addr_list(r["wallets_out"], listed=listed))
        elif r.get("wallets"):
            st.markdown("**Wallets:** " + _addr_list(r["wallets"], listed=listed))
        if r.get("cluster_size", 0) > 1:
            st.markdown(f"**Behavioural cluster:** {r['cluster_size']} wallets "
                        f"({r.get('actor') or 'unattributed cluster'})")
        st.markdown("**Fund flow**")
        paths = r.get("fund_flow_paths") or []
        if paths:
            for p in paths:
                st.markdown(" → ".join(f"`{n}`" for n in p))
            st.caption("Each line is a chain of transaction IDs; money moves left to right.")
        else:
            st.caption("No path to a known-illicit or feed-listed transaction within the hop "
                       "limit.")
    if not r.get("actor"):
        _coverage_panel(st, summary)


def _explanation_tab(st, r: dict) -> None:
    expl = (load(f"{REPORTS}/explanation.json") or {}).get(str(r["node_id"]))
    fid, n_sub = r.get("fidelity"), len(r.get("explanation_subgraph") or [])
    if fid is not None and n_sub:
        st.markdown(f"The model's decision on transaction `{r['node_id']}` can be explained by "
                    f"just **{n_sub} transaction(s)** around it, which keep "
                    f"**{float(fid):.0%}** of its score.")
    c = st.columns(4)
    c[0].metric("Fidelity", _f3(fid),
                help="If the model saw only the drawn transactions, how much of the score is "
                     "kept. Close to 1 = the drawing captures the real reason.")
    c[1].metric("Sparsity", _f3(r.get("sparsity")),
                help="Share of the neighbourhood cut away. Higher = smaller, more focused "
                     "explanation.")
    c[2].metric("Subgraph nodes", n_sub, help="Transactions in the explanation drawing.")
    c[3].metric("Explainer", r.get("explainer") or "-",
                help="SubgraphX, or the GNNExplainer baseline when SubgraphX ran out of time.")
    st.graphviz_chart(explanation_dot(r["node_id"], expl, r), use_container_width=False)
    st.caption("🔴 illicit · 🔵 licit · ⚪ unknown label · gold ring = selected transaction · "
               "gold edges = traced fund-flow path" +
               ("" if expl else " · edges between subgraph nodes not available "
                "(re-run `scripts/demo.py` to write `explanation.json`)"))
    if expl:
        with st.expander("Raw explanation data"):
            st.json(expl)


def _downloads_tab(st, r: dict) -> None:
    nid = r["node_id"]
    st.markdown(f"**This transaction** · STIX bundle `{r.get('stix_bundle_id') or 'unavailable'}`")
    c1, c2 = st.columns(2)
    c1.download_button("Forensic report (.md)", r.get("narrative", "").encode(),
                       file_name=f"report_node_{nid}.md", use_container_width=True,
                       key="dl_one_md")
    bundle = entity_stix_bundle(load(f"{REPORTS}/stix.json") or {}, r.get("wallets") or [])
    if bundle:
        c2.download_button("STIX 2.1 bundle (.json)", json.dumps(bundle, indent=2).encode(),
                           file_name=f"stix_node_{nid}.json", use_container_width=True,
                           key="dl_one_stix")
    else:
        c2.button("STIX 2.1 bundle (.json)", disabled=True, use_container_width=True,
                  key="dl_one_stix_off",
                  help="No wallet address is linked to this transaction, so it has no STIX "
                       "objects of its own; use the combined bundle below.")
    with st.expander("Read the forensic report", expanded=True):
        st.markdown(r.get("narrative", "") or "_No report text._")

    files = (
        ("Combined STIX 2.1 bundle", f"{REPORTS}/stix.json",
         "Every reported wallet as STIX indicators, addresses and relationships."),
        ("Forensic reports (Markdown)", f"{REPORTS}/report.md",
         "Narrative report for every reported transaction."),
        ("Forensic reports (JSON)", f"{REPORTS}/reports.json",
         "Structured reports (risk, attribution, fund flow, explanation)."),
        ("Run summary", f"{REPORTS}/summary.json", "Detector, seed, data fingerprint, counts."),
    )
    present = [(lab, p, d) for lab, p, d in files if os.path.exists(p)]
    if present:
        st.markdown("**The whole run**")
        for lab, path, desc in present:
            c1, c2 = st.columns([3, 1])
            size = os.path.getsize(path)
            c1.markdown(f"**{lab}** · `{os.path.basename(path)}` · {size / 1024:.1f} KB  \n{desc}")
            with open(path, "rb") as fh:
                c2.download_button("Download", fh.read(), file_name=os.path.basename(path),
                                   key=f"dl_{path}", use_container_width=True)


def entity_investigation() -> None:
    """Score -> attribution -> ATT&CK -> STIX -> report for a selected entity
    (Requirements 8.1, 9.3, 9.5, 12.1, 12.2). Missing stages are flagged, upstream still shown."""
    st = _st()
    st.header("Entity investigation")
    if not load_results():
        st.warning("Stage unavailable: no detections yet. Run `scripts/train_detect.py`.")
        return
    reports = load_reports()
    if not reports:
        st.info("Stage unavailable: detection results exist, but no forensic reports yet. "
                "Run `scripts/demo.py` to attribute and explain flagged entities.")
        return

    summary = load_summary() or {}
    n_cti = sum(1 for r in reports if is_cti_linked(r))
    n_named = sum(1 for r in reports if r.get("actor"))
    _guide(st, HOW_ENTITY,
           f"**{len(reports) - n_cti} top alerts** from {_name(summary.get('detector', '?'))} "
           "have a full forensic report"
           + (f", plus **{n_cti} transactions that touch a wallet on a threat feed**" if n_cti
              else "") + f". **{n_named}** of them are attributed to a named actor."
           + (" None of the top alerts is on a feed, so the CTI-linked ones are where "
              "attribution can be seen end to end." if n_cti and not summary.get("attributed")
              else ""))
    options = ["All", "Top alerts"] + (["CTI-linked"] if n_cti else []) + \
        ["Attributed", "Unattributed"]
    filt = st.segmented_control("Show", options, default="All", key="ent_filter") or "All"
    keep = {"All": lambda r: True,
            "Top alerts": lambda r: not is_cti_linked(r),
            "CTI-linked": is_cti_linked,
            "Attributed": lambda r: bool(r.get("actor")),
            "Unattributed": lambda r: not r.get("actor")}[filt]
    shown = [r for r in reports if keep(r)]
    if not shown:
        st.info(f"No {filt.lower()} transactions in this run.")
        return
    r = _entity_table(st, shown)
    st.caption(f"{len(shown)} listed, riskiest first. Click a row to investigate it.")

    st.subheader(f"Transaction {r['node_id']}")
    st.markdown(_plain_words(r))
    tabs = st.tabs(["Summary", "Explanation graph", "Report & downloads"])
    with tabs[0]:
        _summary_tab(st, r, summary)
    with tabs[1]:
        _explanation_tab(st, r)
    with tabs[2]:
        _downloads_tab(st, r)
