"""Overview page: the three pipeline stages at a glance."""
from __future__ import annotations

from ..common import (
    _best_operating_point, _guide, _name, _page_ref, _share, _st, is_cti_linked, label_counts,
    load, load_chain_model, load_coverage, load_data_report, load_reports, load_results,
    load_summary, select_winner, ARTIFACTS,
)

#: time step from which the test period's illicit activity collapses (dark-market shutdown)
SHUTDOWN_STEP = 43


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
                         "Threat feeds).")
    return " ".join(parts) or None


HOW_OVERVIEW = """
**The three boxes are the pipeline, left to right.**

1. **Detect**: a model gives every transaction a risk score. The number is the selected
   detector's quality on a test period it never saw (AUPRC: 0 to 1, higher is better; random
   guessing scores about 0.07 here). The detector is chosen on the *validation* period, never
   on the test set.
2. **Attribute**: flagged items are matched against threat-intelligence feeds to name who is
   behind them. The number is how many named actors were found; most alerts stay unattributed
   because feeds list very few of the wallets in this dataset.
3. **Explain**: every reported transaction gets the small group of neighbouring transactions
   that explains its score, a traced money trail and a written report.

**Fourth box**: the same loop running in real time on a local Bitcoin test network.

**Dataset row.** How many transactions carry each label. *Illicit : licit* shows how rare crime
is. Because crime is rare, plain accuracy is misleading (a model that says "licit" every time
would be over 90% accurate and useless), so the pipeline reports precision, recall, F1 and
AUPRC instead (see the Glossary in the sidebar).

**Chart.** Each bar is one two-week snapshot. Red = illicit, blue = licit; the shaded bands show
which snapshots train the models, which tune them and which test them. The dashed line marks a
dark-market shutdown, after which illicit activity changes and detection gets much harder.
"""


def _link(st, label: str, text: str, icon: str) -> None:
    page = _page_ref(label)
    if page is not None:
        st.page_link(page, label=text, icon=icon)


def _stage_cards(st, results: dict, summary: dict | None, reports: list[dict]) -> None:
    """Detect -> Attribute -> Explain (+ live), one headline number each."""
    c = st.columns(4, gap="small")
    with c[0].container(border=True):
        st.markdown("**1 · Detect**")
        if results:
            bid, best, how = select_winner(results)
            op = _best_operating_point(best)
            st.metric(f"Test AUPRC · {_name(bid)}", f"{best.get('auprc', 0):.3f}",
                      help=f"Selected detector ({how}). Quality over every threshold on unseen "
                           "test data; random guessing scores about 0.07.")
            st.caption(f"Best of {len(results)} detectors"
                       + (f" · catches {op[3]:.0%} of illicit transactions with {op[2]:.0%} of "
                          "its alerts correct" if op and op[2] is not None else ""))
        else:
            st.metric("Test AUPRC", "-")
            st.caption("Run `scripts/train_detect.py`.")
        _link(st, "Model comparison", "Compare the detectors", ":material/leaderboard:")
    with c[1].container(border=True):
        st.markdown("**2 · Attribute**")
        cov = load_coverage()
        if cov:
            st.metric("Named actors found", cov.get("attributed_clusters", 0),
                      help="Groups of wallets that a threat-intelligence feed names "
                           "(ransomware family, scam site, sanctioned entity).")
            st.caption(f"{cov.get('feed_wallets_in_graph', 0)} feed-listed wallets among "
                       f"{cov.get('graph_wallets') or (cov.get('matcher') or {}).get('index_rows', 0):,}"
                       " wallets, so most alerts stay unattributed")
        else:
            st.metric("Named actors found", "-")
            st.caption("Run `scripts/run_attribution.py`.")
        _link(st, "Threat feeds", "See what the feeds contain", ":material/rss_feed:")
    with c[2].container(border=True):
        st.markdown("**3 · Explain**")
        if reports:
            fid = [r["fidelity"] for r in reports if r.get("fidelity") is not None]
            st.metric("Forensic reports", len(reports),
                      help="Each has a risk score, attribution, an explanation subgraph, a "
                           "traced money trail and a STIX 2.1 record.")
            cti = sum(1 for r in reports if is_cti_linked(r))
            st.caption((f"{len(reports) - cti} top alerts + {cti} CTI-linked" if cti
                        else "top alerts")
                       + (f" · mean explanation fidelity {sum(fid) / len(fid):.2f}" if fid else ""))
        else:
            st.metric("Forensic reports", "-")
            st.caption("Run `scripts/demo.py`.")
        _link(st, "Entity investigation", "Investigate a transaction", ":material/person_search:")
    with c[3].container(border=True):
        st.markdown("**Live · in real time**")
        state = load(f"{ARTIFACTS}/live/state.json")
        m = (state or {}).get("metrics") or {}
        if state and m.get("precision") is not None:
            st.metric("Live precision", _share(m["precision"]),
                      help="Share of the live alerts that really are attacker addresses, "
                           "checked against the simulator's answer key.")
            model = state.get("model") or load_chain_model()
            st.caption(f"recall {_share(m['recall'])} · {state.get('alerts', 0)} alerts over "
                       f"{state.get('height', 0)} blocks"
                       + (" · rules + trained model" if model else " · rules only"))
        else:
            st.metric("Live precision", "-")
            st.caption("Start the live demo with the start script.")
        _link(st, "Live chain", "Watch the live chain", ":material/currency_bitcoin:")


def _timeline(st, dr: dict) -> None:
    """Labelled transactions per time step, with the split bands and the shutdown marker."""
    import altair as alt
    import pandas as pd

    per = pd.DataFrame(dr["per_time_step"])
    long = per.melt(id_vars="time_step", value_vars=["illicit", "licit"],
                    var_name="Label", value_name="Transactions")
    splits = ((dr.get("split") or {}).get("splits")) or {}
    bands = []
    for name, shown in (("train", "Train"), ("val", "Validation"), ("test", "Test")):
        ts = (splits.get(name) or {}).get("time_steps")
        if ts:
            bands.append({"Split": shown, "from": ts[0] - 0.5, "to": ts[1] + 0.5,
                          "mid": (ts[0] + ts[1]) / 2})
    st.subheader("Labelled transactions per time step")
    which = st.segmented_control("Show", ["Illicit only", "Illicit and licit"],
                                 default="Illicit only", key="ov_series") or "Illicit only"
    data = long if which != "Illicit only" else long[long["Label"] == "illicit"]
    xs = alt.Scale(domain=[0.5, float(per["time_step"].max()) + 0.5], nice=False)
    x = alt.X("time_step:Q", title="Time step (two-week snapshot)", scale=xs,
              axis=alt.Axis(tickMinStep=1))
    bars = alt.Chart(data).mark_bar(size=9).encode(
        x=x, y=alt.Y("Transactions:Q", stack="zero"),
        color=alt.Color("Label:N", scale=alt.Scale(domain=["illicit", "licit"],
                                                   range=["#e5534b", "#539bf5"])),
        tooltip=["time_step", "Label", alt.Tooltip("Transactions:Q", format=",")])
    layers = []
    if bands:
        b = pd.DataFrame(bands)
        layers.append(alt.Chart(b).mark_rect(opacity=0.10).encode(
            x=alt.X("from:Q", scale=xs), x2="to:Q",
            color=alt.Color("Split:N", legend=None, scale=alt.Scale(
                domain=["Train", "Validation", "Test"],
                range=["#adbac7", "#e0823d", "#57ab5a"]))))
        layers.append(alt.Chart(b).mark_text(dy=-6, baseline="bottom", color="#adbac7").encode(
            x=alt.X("mid:Q", scale=xs), y=alt.value(0), text="Split:N"))
    layers.append(bars)
    if per["time_step"].max() >= SHUTDOWN_STEP:
        mark = pd.DataFrame({"x": [SHUTDOWN_STEP - 0.5], "label": ["dark-market shutdown"]})
        rule = alt.Chart(mark).mark_rule(strokeDash=[4, 4], color="#e5534b").encode(
            x=alt.X("x:Q", scale=xs))
        layers += [rule, rule.mark_text(align="left", dx=4, color="#e5534b").encode(
            text="label", y=alt.value(14))]
    st.altair_chart(alt.layer(*layers).resolve_scale(color="independent")
                    .properties(height=300, padding={"top": 18}), use_container_width=True)
    rule_text = (dr.get("split") or {}).get("rule")
    st.caption((f"Split rule: {rule_text}. " if rule_text else "")
               + "Models learn from the earlier steps and are graded on the later ones, like "
               f"predicting the future. From step {SHUTDOWN_STEP} a large dark market has shut "
               "down and illicit behaviour changes: the detectors, trained on earlier steps, "
               "miss almost all of it (see Stream replay).")


def overview() -> None:
    """The pipeline at a glance: Detect -> Attribute -> Explain, then the dataset."""
    st = _st()
    st.header("Overview")
    dr = load_data_report()
    results = load_results()
    summary = load_summary()
    if dr is None and not results:
        st.info("No artifacts found yet. Run `scripts/build_data.py` and "
                "`scripts/train_detect.py` first.")
        return
    st.caption("Bitcoin transactions are scored for money laundering (**detect**), matched "
               "against threat-intelligence feeds to name who is behind them (**attribute**), "
               "and every alert is backed by evidence an investigator can read (**explain**).")
    _stage_cards(st, results, summary, load_reports())
    _guide(st, HOW_OVERVIEW, overview_summary(dr, results, summary))

    if dr:
        g = dr.get("graph") or {}
        st.subheader("The dataset")
        st.caption(f"Dataset **{dr.get('dataset', '?')}** · fingerprint "
                   f"`{str(dr.get('fingerprint', '?'))[:16]}` · "
                   f"{g.get('num_nodes', '?'):,} transactions · {g.get('num_edges', '?'):,} "
                   f"payment links · {g.get('num_features', '?')} features each"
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
        if dr.get("per_time_step"):
            _timeline(st, dr)
