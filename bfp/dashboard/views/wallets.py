"""Wallets & actors page: the Elliptic++ wallet graph, its detector and CTI attribution."""
from __future__ import annotations

import os

from ..common import (
    ARTIFACTS, REPORTS, WALLETS, _best_operating_point, _cache, _guide, _mtime, _page_ref, _st,
    load, load_coverage, load_wallet_result, money,
)

HOW_WALLETS = """
The other batch pages work on **transactions**. This page uses the **Elliptic++ wallet graph**:
one node per Bitcoin address, linked when money moves between them. Threat-intelligence feeds
list *addresses*, so this is where attribution can actually happen.

- **Top row**: size of the wallet dataset and how rare illicit wallets are.
- **Wallet detector**: a GraphSAGE model scored on wallets it never saw. Its **operating
  threshold** is tuned on the validation wallets (steps 30-34), not left at 0.5: this model's
  scores run high, so at 0.5 it would flag a large share of all wallets. *Flagged* is the share
  of wallets at or above the tuned threshold.
- **Score distribution**: how the risk scores of known illicit and licit wallets spread out. Good
  separation = illicit bars on the right, licit on the left. The dashed line is the threshold.
- **Named actors**: wallets that appear on a CTI feed (Ransomwhere, CryptoScamDB, OFAC), the group
  each belongs to, what the feed says about it, its ATT&CK techniques, and a STIX 2.1 bundle to
  download.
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
    out = {"n": int(s.size), "flagged": int(flag.sum()), "flag_rate": float(flag.mean()),
           "threshold": float(threshold)}
    for name, v in (("illicit", 1), ("licit", 0)):
        m = y == v
        out[f"{name}_flag_rate"] = float(flag[m].mean()) if m.any() else None
    return out


def actor_rows(clusters: list[dict]) -> list[dict]:
    """One table row per named actor, with what the feeds say about it."""
    rows = []
    for c in clusters:
        if not c.get("label"):
            continue
        n = len(c.get("wallets") or [])
        rows.append({
            "actor": c["label"],
            "feed": ", ".join(c.get("feeds") or []) or "-",
            "what the feed says": ", ".join((c.get("categories") or [])
                                            + (c.get("entity_types") or [])
                                            + (c.get("subcategories") or [])) or "-",
            "sanction programmes": ", ".join(c.get("programs") or []) or "-",
            "ransom payments": c.get("n_payments"),
            "ransom received": c.get("amount_usd"),
            "active": (f"{c['first_seen'][:10]} to {c['last_seen'][:10]}"
                       if c.get("first_seen") and c.get("last_seen") else "-"),
            "wallets in dataset": n,
            "flagged": f"{c.get('wallets_flagged', 0)} of {n}" if "wallets_flagged" in c else "-",
            "ATT&CK": ", ".join(c.get("attack_techniques") or []) or "-",
        })
    return rows


def wallets() -> None:
    """Wallet-level detection + CTI attribution (Elliptic++ wallets)."""
    st = _st()
    st.header("Wallets & actors")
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
    res = load_wallet_result()
    cov = load_coverage()
    tuned = (res or {}).get("threshold")
    thr = float(tuned) if tuned is not None else 0.5
    scores_p, labels_p = f"{ARTIFACTS}/scores_wallets.npy", f"{WALLETS}/graph/labels.npy"
    sc = lab = stats = None
    if os.path.exists(scores_p) and os.path.exists(labels_p):
        sc, lab = _wallet_scores(scores_p, labels_p, _mtime(scores_p))
        if len(sc) == len(lab):
            stats = wallet_flag_stats(sc, lab, thr)

    parts = [f"The wallet graph holds **{g.get('num_nodes', 0):,} Bitcoin addresses**; "
             f"{lc.get('illicit', 0):,} are labelled illicit "
             f"({(g.get('class_imbalance') or {}).get('illicit_to_licit', '?')} illicit : licit)."]
    if res:
        parts.append(f"The wallet detector reaches test AUPRC **{res.get('auprc', 0):.2f}**.")
    if stats:
        parts.append(f"At its {'validation-tuned ' if tuned is not None else 'default '}"
                     f"threshold of {thr:.2f} it flags **{stats['flag_rate']:.1%}** of all "
                     f"wallets ({illicit_share:.1%} are known illicit).")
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
        c = st.columns(5)
        c[0].metric("Test AUPRC", f"{res.get('auprc', 0):.4f}",
                    help="Quality over every threshold on test wallets (steps 35-49).")
        c[1].metric("Validation AUPRC",
                    "-" if res.get("val_auprc") is None else f"{res['val_auprc']:.4f}",
                    help="On the validation wallets (steps 30-34), where the threshold is tuned.")
        c[2].metric("Best illicit F1", f"{op[1]:.4f}" if op else "-",
                    help=(f"Precision {op[2]:.2f}, recall {op[3]:.2f} at its best-F1 cut-off"
                          if op and op[2] is not None else None))
        c[3].metric("Operating threshold", f"{thr:.2f}",
                    help="Tuned on validation F1." if tuned is not None else
                    "Default 0.5: no tuned threshold saved. Re-run "
                    "`scripts/train_wallet_detector.py`.")
        if stats:
            c[4].metric("Flagged", f"{stats['flag_rate']:.1%}",
                        help=f"{stats['flagged']:,} of {stats['n']:,} wallets have a risk score "
                             f"of {thr:.2f} or more.")
    else:
        st.caption("No wallet detector results (`artifacts/results_wallets/`). Run "
                   "`scripts/train_wallet_detector.py`.")
    if stats:
        if tuned is None:
            st.warning("**Threshold not tuned:** these numbers use the default 0.5. Re-run "
                       "`scripts/train_wallet_detector.py`, which tunes the threshold on the "
                       "validation wallets and saves it.", icon=":material/tune:")
        elif res and res.get("flag_rate_at_0.5") is not None:
            st.caption(f"At the default 0.5 the same scores would flag "
                       f"{res['flag_rate_at_0.5']:.0%} of all wallets; tuning on validation "
                       f"brings that to {stats['flag_rate']:.1%}, catching "
                       f"{stats['illicit_flag_rate']:.0%} of known-illicit wallets and "
                       f"{stats['licit_flag_rate']:.1%} of known-licit ones.")
        bins = np.linspace(0, 1, 21)
        rows = []
        for name, v in (("illicit", 1), ("licit", 0)):
            h, _ = np.histogram(sc[lab == v], bins=bins)
            rows += [{"label": name, "risk score": float(bins[i]) + 0.025,    # bin centre
                      "share of wallets": h[i] / max(1, h.sum())} for i in range(len(h))]
        hist = alt.Chart(pd.DataFrame(rows)).mark_bar(opacity=0.8, size=14).encode(
            x=alt.X("risk score:Q", title="Risk score (bins of 0.05)",
                    scale=alt.Scale(domain=[0, 1], nice=False)),
            y=alt.Y("share of wallets:Q", stack=None, axis=alt.Axis(format="%")),
            color=alt.Color("label:N", scale=alt.Scale(domain=["illicit", "licit"],
                                                       range=["#b42318", "#2e77d0"])),
            tooltip=["label", alt.Tooltip("risk score:Q", format=".2f"),
                     alt.Tooltip("share of wallets:Q", format=".1%")])
        cut = alt.Chart(pd.DataFrame({"x": [thr], "t": [f"threshold {thr:.2f}"]})).mark_rule(
            strokeDash=[4, 4], color="#adbac7").encode(x="x:Q")
        st.altair_chart((hist + cut + cut.mark_text(align="left", dx=4, color="#adbac7").encode(
            text="t", y=alt.value(10))).properties(height=240), use_container_width=True)
        st.caption("Risk-score distribution of wallets with a known label, each label scaled to "
                   "100%. Overlap between red and blue is where the detector confuses them; "
                   "everything right of the dashed line is flagged.")

    st.subheader("Named actors (CTI attribution)")
    clusters = load(f"{REPORTS}/attribution/clusters.json") or []
    named = [c for c in clusters if c.get("label")]
    if not named:
        st.caption("No attribution run yet. `python scripts/run_attribution.py --scores "
                   "artifacts/scores_wallets.npy`.")
    else:
        st.dataframe(pd.DataFrame(actor_rows(named)), hide_index=True,
                     use_container_width=True, column_config={
                         "ransom payments": st.column_config.NumberColumn(format="%d"),
                         "ransom received": st.column_config.NumberColumn(
                             format="$%.0f", help="Ransomwhere: USD at payment time"),
                         "flagged": st.column_config.TextColumn(
                             help="Wallets of this actor the wallet detector flagged"),
                         "sanction programmes": st.column_config.TextColumn(
                             help="OFAC programme(s) the party is sanctioned under")})
        total = sum(c.get("amount_usd") or 0 for c in named)
        st.caption("A sanctions listing is a legal status, not an observed technique, so OFAC "
                   "actors carry no ATT&CK mapping."
                   + (f" The ransomware actors found here received {money(total)} in recorded "
                      "ransom payments." if total else ""))
        pick = st.selectbox("STIX 2.1 bundle for", named, key="actor_pick",
                            format_func=lambda c: f"{c['label']} ({c['actor_id']})")
        if pick.get("wallets"):
            st.markdown("**Addresses:** " + ", ".join(f"`{w}`" for w in pick["wallets"][:8])
                        + (f" … (+{len(pick['wallets']) - 8} more)"
                           if len(pick["wallets"]) > 8 else ""))
        path = f"{REPORTS}/attribution/stix/{pick['actor_id']}.json"
        if os.path.exists(path):
            with open(path, "rb") as fh:
                st.download_button(f"Download {pick['label']} STIX bundle", fh.read(),
                                   file_name=f"{pick['actor_id']}.json", key="actor_dl")
        else:
            st.caption("No bundle file for this actor.")
    page = _page_ref("Threat feeds")
    if page is not None:
        st.page_link(page, label="How much of each feed is in this graph, and what the feeds "
                                 "contain", icon=":material/rss_feed:")
