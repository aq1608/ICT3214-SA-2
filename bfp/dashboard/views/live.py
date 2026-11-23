"""Live chain page: the real-time regtest monitor (reads artifacts/live/, written by bfp.chain)."""
from __future__ import annotations

import json
import os

from ..common import (
    CAMPAIGN_STAGES, LIVE, LIVE_STALE_S, RULE_LABELS, _ago, _load_json, _share, _st,
    load_chain_model, staleness_s,
)
from .control import _attack_button

#: alert["detected_by"] -> table text
DETECTOR_NAMES = {"rules": "rules", "model": "trained model"}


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


#: the three panels of "What this demo shows" (what runs / the buttons / what it proves)
LIVE_ABOUT = (
    ("What is running",
     "A private Bitcoin network (**regtest**, no real coins) mines a block every 5 s. The "
     "**simulator** sends normal payments, including licit look-alikes (exchange batch payouts, "
     "merchant sweeps) as false-positive traps. The **monitor** runs Detect → Attribute → "
     "Explain on every new block with two detectors: **rules** and a **trained Random Forest** "
     "that never sees the threat feed."),
    ("Start attack / Stop attack",
     "**Start attack** launches a simulated *DemoLocker* ransomware campaign, one stage per "
     "block: ransom payment (address published on a simulated CTI feed) → 5-hop **peel chain** → "
     "**fan-out** to 8 mules → **sweep** to one address → **cash-out** to an exchange. A red "
     "banner names the current stage. **Stop attack** ends the campaign on the next block and "
     "turns the automatic campaigns off; alerts already raised stay. Without a click, the "
     "simulator also starts a campaign by itself at round 8 and every 40 blocks after that."),
    ("What it proves",
     "**Real time**: each block is scored in milliseconds; attackers are usually flagged in the "
     "block they first appear. **Attribution**: alerts are linked to DemoLocker *through the "
     "fund flow*. **Explanation**: reasons, fund-flow graph, STIX. **Measured**: the simulator "
     "knows the real attacker addresses, so precision and recall are checked live, false alarms "
     "included."),
)

HOW_LIVE = """
A real Bitcoin node runs on this computer on a private test network (*regtest*). A simulator makes
ordinary payments every few seconds and, when asked, runs a **simulated ransomware laundering
campaign**. The monitor reads every new block, scores every address, and this page shows its output.

**Two detectors score every address.**
- **Rules**: hand-written laundering patterns (peel chain, fan-out, sweep ...) plus how close the
  address is to one listed on the threat-intelligence (CTI) feed.
- **Trained model**: a Random Forest that *learned* what laundering looks like from labelled data
  an earlier simulation generated (a different random seed, so different traffic). It sees
  behaviour only and is never shown the CTI feed.

An address becomes an alert when either detector crosses its threshold. *Detector comparison*
shows what each would have caught alone.

**Top row.**
- **Block height**: how many blocks the chain has (it grows by one every few seconds).
- **Addresses / Transactions**: how much activity the monitor has seen so far.
- **Alerts**: addresses flagged by either detector.
- **Precision** (recall shown underneath): checked against the simulator's answer key. Precision =
  share of alerts that really are attacker addresses; recall = share of attacker addresses caught.
- **Block latency**: time to read and score one block. The budget is 2,000 ms.

**Red banner**: a campaign is running; it names the current stage and what it means.

**Alerts tab**: one row per flagged address. *risk* = the higher of the two detectors' scores;
*detected by* = which detector(s) flagged it; *attribution* = criminal group named by the CTI feed
("linked to … (fund flow)" = not on the feed itself, but its money traces back to that group);
*link to CTI* = how many hops the money is from the listed ransom address; *ground truth* = the
address's real role in the simulated attack (only knowable because it is simulated). *Chain
activity* lists the simulator's latest transactions: red dots = part of the attack.

**Investigate tab**: pick an alert. The orange chart shows **why the rules flagged it**: every
address starts at -2.6 and each matching rule adds its bar; above 2.6 points in total the rule
score passes 0.5. The purple chart shows **what drove the trained model's score**: how much the
score drops when one behaviour is reset to what a normal address looks like.

**Fund-flow graph tab**: dark red = on the CTI feed, orange = flagged (with its risk), grey =
other. Arrows are payments labelled in BTC; "N hop(s)" = distance from the listed address; the
blue border is the alert you picked.

**Detection quality tab**: the two detectors side by side, which laundering stage each catches,
new alerts per block, and how long each block took to process.

**Data tab**: the whole run as a labelled dataset (this is what the trained model is trained on),
and the live STIX 2.1 bundle.
"""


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
    """Per-stage detection table rows from the monitor's ``metrics.by_role``.

    When the monitor runs a trained model the rows also say how many addresses
    each detector flagged on its own."""
    rows = []
    for role, d in sorted(by_role.items(), key=lambda kv: STAGE_LABELS.get(kv[0], "9" + kv[0])):
        total, flagged = int(d.get("total", 0)), int(d.get("flagged", 0))
        row = {"stage": STAGE_LABELS.get(role, role.replace("_", " ")),
               "addresses": total, "flagged": flagged,
               "caught": flagged / total if total else None}
        if "flagged_model" in d:
            row["by rules"] = int(d.get("flagged_rules", 0))
            row["by trained model"] = int(d["flagged_model"])
        row["counts as attacker"] = "yes" if d.get("illicit", True) else "no"
        rows.append(row)
    return rows


def _count(n: int, noun: str) -> str:
    """'1 false alarm' / '3 false alarms'."""
    return f"{n} {noun}" + ("" if n == 1 else "s")


def detector_rows(by_detector: dict) -> list[dict]:
    """Rules vs trained model vs either: one row each (``metrics.by_detector``)."""
    names = {"rules": "Rules + anomaly", "model": "Trained model (behaviour only)",
             "either": "Either (what the monitor alerts on)"}
    return [{"detector": names[k], "alerts": d.get("flagged"),
             "attacker addresses caught": d.get("true_positives"),
             "false alarms": d.get("false_positives"), "missed": d.get("missed"),
             "precision": d.get("precision"), "recall": d.get("recall"),
             "blocks to detect": d.get("mean_blocks_to_detect")}
            for k, d in by_detector.items() if k in names]


def _detector_panel(st, state: dict) -> None:
    """Rules vs trained model: what each catches on its own."""
    import pandas as pd

    m = state.get("metrics") or {}
    model = state.get("model")
    st.subheader("Detector comparison: rules vs trained model")
    if not model:
        st.info("Only the rule detector is running. Train the model on simulator-generated "
                "data with `scripts\\docker.ps1 train-live` (about 15 minutes), then start the "
                "demo again; the monitor picks it up automatically.", icon=":material/school:")
        return
    by = m.get("by_detector") or {}
    if by:
        st.dataframe(pd.DataFrame(detector_rows(by)), hide_index=True,
                     use_container_width=True, column_config={
                         "precision": st.column_config.NumberColumn(
                             format="%.3f", help="Share of this detector's alerts that are "
                                                 "attacker addresses"),
                         "recall": st.column_config.NumberColumn(
                             format="%.3f", help="Share of attacker addresses it flagged"),
                         "blocks to detect": st.column_config.NumberColumn(
                             format="%.2f", help="Mean blocks between an attacker address "
                                                 "first appearing and this detector flagging "
                                                 "it")})
    delay = state.get("feed_delay_blocks") or 0
    rules, mod = by.get("rules") or {}, by.get("model") or {}
    if rules.get("recall") is not None and mod.get("recall") is not None:
        st.caption(
            f"The rules know the ransom address from the CTI feed"
            + (f" (published {delay} blocks late in this run)" if delay else "")
            + f" and reach recall {_share(rules['recall'])}. The trained model never sees the "
            f"feed and reaches recall {_share(mod['recall'])} from behaviour alone, with "
            f"{_count(mod.get('false_positives', 0), 'false alarm')}. The model matters most when the "
            "feed is late or silent: set `BFP_FEED_DELAY=12` before starting to see it.")
    rep = load_chain_model() or {}
    t = rep.get("test") or {}
    st.markdown(
        f"**About the trained model.** `{model.get('id')}`, a Random Forest trained on "
        f"**{model.get('train_rows') or 0:,} labelled snapshots** from "
        f"**{model.get('train_campaigns') or '?'} simulated campaigns** generated in a separate "
        f"session (simulator seed {model.get('training_seed') or '?'}; this chain uses another "
        f"seed). Threshold {model.get('threshold')}, tuned on held-out validation campaigns."
        + (f" On the {((rep.get('split') or {}).get('test') or {}).get('campaigns', '?')} "
           f"held-out test campaigns of that session it caught {t.get('true_positives')} of "
           f"{t.get('illicit_addresses')} attacker addresses with "
           f"{_count(t.get('false_positives') or 0, 'false alarm')} (snapshot AUPRC "
           f"{t.get('snapshot_auprc', 0):.3f})."
           if t.get("illicit_addresses") else ""))
    imp = rep.get("feature_importances") or {}
    if imp:
        import altair as alt

        from bfp.chain.learned import FEATURE_LABELS

        df = pd.DataFrame([{"behaviour": FEATURE_LABELS.get(k, k), "importance": v}
                           for k, v in list(imp.items())[:8]])
        st.caption("What the model learned to look at (feature importance; none of these "
                   "comes from the CTI feed)")
        st.altair_chart(alt.Chart(df).mark_bar(color="#986ee2").encode(
            x=alt.X("importance:Q", title="Importance"),
            y=alt.Y("behaviour:N", sort="-x", title=None, axis=alt.Axis(labelLimit=280)),
            tooltip=["behaviour", alt.Tooltip("importance:Q", format=".3f")])
            .properties(height=40 + 30 * len(df)), use_container_width=True)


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
                     "by rules": st.column_config.NumberColumn(
                         help="Flagged by the rule detector"),
                     "by trained model": st.column_config.NumberColumn(
                         help="Flagged by the trained model"),
                     "counts as attacker": st.column_config.TextColumn(
                         help="Exchange deposits receive the cash-out but belong to the exchange, "
                              "so flagging them would be a false alarm")})
    st.caption("Checked against the simulator's answer key: which steps of the laundering "
               "campaign the monitor flags, and which slip through.")


def _live_dataset_downloads(st) -> None:
    """The live run as a labelled dataset (generated by the simulator)."""
    files = [("Addresses (labelled)", f"{LIVE}/dataset_addresses.csv",
              "one row per address: role in the simulated campaign, illicit 0/1, CTI-listed, "
              "flagged and by which detector, risk score, behavioural features"),
             ("Payments", f"{LIVE}/dataset_payments.csv",
              "one row per payment between two addresses (BTC, transaction id)"),
             ("Snapshots (training data)", f"{LIVE}/dataset_snapshots.csv",
              "one row per address per block it was active in, with its features exactly as "
              "scored at that moment; what `scripts/train_chain_detector.py` trains on")]
    present = [f for f in files if os.path.exists(f[1])]
    st.subheader("Generated dataset")
    if not present:
        st.caption("The monitor exports the whole run as a labelled dataset "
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


def _detected_by(a: dict) -> str:
    return " + ".join(DETECTOR_NAMES.get(b, b) for b in a.get("detected_by") or ["rules"])


def _alerts_tab(st, alerts: list[dict], state: dict, sim: dict, explorer: str) -> None:
    import pandas as pd

    st.subheader("Alerts")
    if not alerts:
        st.info("No alerts yet. Press **Start attack** (top of the page) to run a "
                "simulated laundering campaign.")
    else:
        df = pd.DataFrame([{
            "address": f"{a['address'][:12]}…{a['address'][-6:]}", "risk": a["max_score"],
            "detected by": _detected_by(a),
            "attribution": a.get("attribution") or (
                f"linked to {a['linked_to'].get('family')} (fund flow)"
                if (a.get("linked_to") or {}).get("family") else "unattributed"),
            "link to CTI": (f"{a['linked_to']['hops']} hop(s) from {a['linked_to']['family']}"
                            if a.get("linked_to") else "-"),
            "ATT&CK": ", ".join(a.get("attack_techniques") or []) or "-",
            "ground truth": a.get("role") or "not attacker",
            "alert @ block": a["first_alert_height"],
        } for a in alerts])
        if len(alerts) < (state.get("alerts") or 0):
            st.caption(f"Showing the {len(alerts)} riskiest of {state['alerts']} alerts.")
        col = st.column_config.TextColumn
        st.dataframe(df, hide_index=True, use_container_width=True, height=300,
                     column_config={
                         "risk": st.column_config.ProgressColumn(
                             "risk", min_value=0.0, max_value=1.0, format="%.2f",
                             help="The higher of the two detectors' scores, 0 to 1"),
                         "detected by": col(help="Which detector(s) flagged it: the rules, "
                                                 "the trained model, or both"),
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
    st.subheader("Chain activity")
    st.caption(":red[●] part of the simulated attack · :gray[●] normal traffic")
    ev = sim.get("events", [])[:14]
    if not ev:
        st.caption("Simulator has not reported yet.")
    else:
        with st.container(height=260, border=True):   # scrolls instead of growing
            for e in ev:
                tx = e["txids"][0] if e.get("txids") else None
                link = ((f" · [tx]({explorer}/tx/{tx})" if explorer
                         else f" · `{tx[:10]}…`") if tx else "")
                icon = ":red[●]" if e.get("illicit") else ":gray[●]"
                st.markdown(f"{icon} `{e['time']}` {e['text']}{link}")


def _investigate_tab(st, alerts: list[dict], pick: str, state: dict, explorer: str) -> None:
    import altair as alt
    import pandas as pd

    a = next(x for x in alerts if x["address"] == pick)
    model = state.get("model") or {}
    c1, c2 = st.columns([2, 3])
    with c1:
        st.markdown(f"**Verdict:** {a.get('verdict')} · risk **{a['max_score']:.3f}**")
        st.markdown(f"**Detected by:** {_detected_by(a)}")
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
        st.markdown(f"**Ground truth:** {a.get('role') or 'not an attacker address'}")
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
            st.markdown("**Why the rules flagged it**")
            chart = alt.Chart(ex).mark_bar(color="#f79009").encode(
                x=alt.X("contribution:Q", title="Points added to suspicion"),
                y=alt.Y("reason:N", sort="-x", title=None, axis=alt.Axis(labelLimit=260)),
                tooltip=["reason", "why", alt.Tooltip("contribution:Q", format=".2f")])
            st.altair_chart(chart.properties(height=40 + 30 * len(ex)),
                            use_container_width=True)
            rule_score = a.get("rule_score", a.get("score", a["max_score"]))
            st.caption(f"Every address starts at {BIAS:g} and needs more than {-BIAS:g} "
                       f"points to be flagged. This one scored **{total:.2f} points** "
                       f"→ {BIAS:g} + {total:.2f} = {BIAS + total:+.2f} → rule score "
                       f"**{float(rule_score):.3f}**.")
            with st.popover("What each reason means"):
                for lab, why in zip(ex["reason"], ex["why"]):
                    st.markdown(f"**{lab}**: {why}")
        elif model:
            st.caption("No rule matched this address: it was flagged by the trained model only.")
        mx = pd.DataFrame(a.get("model_explanation") or [])
        if not mx.empty:
            ms = a.get("max_model_score", a.get("model_score"))
            st.markdown("**What drove the trained model's score**"
                        + (f" ({float(ms):.3f}, threshold {model.get('threshold')})"
                           if ms is not None else ""))
            mx["effect"] = ["raised the score" if c > 0 else "lowered the score"
                            for c in mx["contribution"]]
            mx["behaviour"] = [f"{lab} = {val:g}" for lab, val in zip(mx["label"], mx["value"])]
            chart = alt.Chart(mx).mark_bar().encode(
                x=alt.X("contribution:Q", title="Change in the model's score"),
                y=alt.Y("behaviour:N", sort="-x", title=None, axis=alt.Axis(labelLimit=300)),
                color=alt.Color("effect:N", legend=None, scale=alt.Scale(
                    domain=["raised the score", "lowered the score"],
                    range=["#986ee2", "#768390"])),
                tooltip=["behaviour", "effect", alt.Tooltip("contribution:Q", format="+.3f")])
            st.altair_chart(chart.properties(height=40 + 30 * len(mx)),
                            use_container_width=True)
            st.caption("How much the model's score drops when that one behaviour is reset to "
                       "what a normal address looks like. No CTI information is used.")
    with st.expander("Forensic report"):
        st.markdown(a.get("report_md", ""))
        st.download_button("Download report (.md)", a.get("report_md", "").encode(),
                           file_name=f"live_report_{pick[:12]}.md", key="live_dl_md")


def _graph_tab(st, graph: dict, pick: str) -> None:
    scope = st.segmented_control(
        "Show", ["1 hop", "2 hops", "3 hops", "4 hops", "All alerts"], default="3 hops",
        key="live_graph_scope",
        help="How far from the picked alert to draw, counted in payments. "
             "'All alerts' draws every alert at once (smaller).") or "3 hops"
    only = None if scope == "All alerts" else live_neighbourhood(
        graph, pick, int(scope.split()[0]))
    st.caption(":red[■] on the CTI feed (ransom address) · :orange[■] flagged, with its risk "
               "· :gray[■] other address · arrows = payments in BTC · \"N hop(s)\" = "
               "distance from the listed address · blue border = the alert picked above")
    if only is not None and len(only) <= 1:
        st.info("The picked alert has no payments to or from other drawn addresses; "
                "choose more hops or 'All alerts'.")
    else:
        st.graphviz_chart(live_graph_dot(graph, selected=pick, only=only),
                          use_container_width=True)


def _quality_tab(st, state: dict, timeline: list[dict]) -> None:
    import pandas as pd

    _detector_panel(st, state)
    _live_by_stage(st, state.get("metrics") or {})
    tl = pd.DataFrame(timeline)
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

    with st.expander("What this demo shows", icon=":material/school:", expanded=True):
        cols = st.columns(3, gap="small")
        for col, (title, body) in zip(cols, LIVE_ABOUT):
            with col.container(border=True):
                st.markdown(f"**{title}**")
                st.markdown(body)
    with st.expander("How to read this page", icon=":material/help:"):
        st.markdown(HOW_LIVE)
    age0 = staleness_s(state0.get("updated"))
    offline = age0 is not None and age0 > LIVE_STALE_S
    from .control import _auto_refresh, updates_switch
    auto = updates_switch(st, "live_auto", default=not offline,
                          paused_hint="Scroll and read; resume to follow new blocks."
                          + (" (Paused by default while the monitor is offline.)"
                             if offline else ""))

    def _live() -> None:
        # inside the refreshed part, so the buttons' enabled / "Campaign running" state
        # stays current
        _, right = st.columns([1, 1])
        with right:
            _attack_button(st, _load_json(f"{LIVE}/simulator.json"), key="live_attack")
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
                    help="Addresses flagged by either detector (rules at "
                         f"{s.get('threshold', 0.5)}"
                         + (f", trained model at {s['model'].get('threshold')}"
                            if s.get("model") else "") + ").")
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
        delay, waiting = s.get("feed_delay_blocks") or 0, s.get("feed_entries_waiting") or 0
        if delay:
            st.warning(f"**Feed delay on:** each CTI entry reaches the monitor {delay} blocks "
                       f"after its ransom payment ({waiting} not published yet). Until then "
                       "only behaviour can give a campaign away.", icon=":material/schedule:")
        st.caption(f"Monitor updated {s.get('updated', '?')} · detectors: `{s.get('detector')}`"
                   + (f" + `{s['model'].get('id')}`" if s.get("model") else " (rules only)")
                   + f" · window {s.get('window_blocks')} blocks · "
                   f"{s.get('listed', 0)} CTI-listed address(es) · mean blocks-to-detect "
                   f"{m.get('mean_blocks_to_detect', '-')}")

        pick = None
        if alerts:
            addrs = [a["address"] for a in alerts]
            pick = st.selectbox("Alert to investigate", addrs, key="live_pick",
                                format_func=lambda x: _live_alert_label(alerts, x),
                                help="Used by the Investigate and Fund-flow graph tabs.")
        tabs = st.tabs(["Alerts", "Investigate", "Fund-flow graph", "Detection quality", "Data"])
        with tabs[0]:
            _alerts_tab(st, alerts, s, sim, explorer)
        with tabs[1]:
            if pick:
                _investigate_tab(st, alerts, pick, s, explorer)
            else:
                st.info("No alerts yet: nothing to investigate.")
        with tabs[2]:
            if pick:
                _graph_tab(st, d["graph"], pick)
            else:
                st.info("No alerts yet: nothing to draw.")
        with tabs[3]:
            _quality_tab(st, s, d["timeline"])
        with tabs[4]:
            _live_dataset_downloads(st)
            if d["stix"]:
                st.subheader("Threat intelligence")
                st.download_button("Download live STIX 2.1 bundle",
                                   json.dumps(d["stix"], indent=2).encode(),
                                   file_name="live_stix.json", key="live_dl_stix")

    # timed fragment while auto is on (keeps polling while offline, so it resumes by
    # itself); the page is idle between updates - see views.control._auto_refresh
    _auto_refresh(st, _live, auto)
