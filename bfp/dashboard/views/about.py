"""About page: the project's aim, data, architecture, method and results in one place.

Everything a first-time viewer needs before the detailed pages: why the project exists, which
datasets it uses and what each is for, how the pieces fit together, how the data is prepared and
analysed (and why), and the headline results. Numbers come from the artifacts where they exist.
"""
from __future__ import annotations

from ..common import (
    ARTIFACTS, _name, _page_ref, _share, _st, label_counts, load, load_chain_model,
    load_coverage, load_data_report, load_results, load_synth_report, method_name, select_winner,
)

ARCH_DOT = """digraph A {
rankdir=TB; bgcolor="transparent"; nodesep=0.35; ranksep=0.35; compound=true;
node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=13,
      fillcolor="#e4e7ec", color="#adbac7"];
edge [color="#888888", fontname="Helvetica", fontsize=11, fontcolor="#adbac7"];
subgraph cluster_batch { label="Batch pipeline (scripts/demo.py)"; fontcolor="#adbac7";
  fontname="Helvetica"; color="#57606a"; style="rounded,dashed";
  raw [label="Raw data\\nElliptic++ CSVs\\nOFAC · Ransomwhere · CryptoScamDB", fillcolor="#fff1c2"];
  build [label="1 · Data build\\ngraph · temporal split\\naddress index"];
  synth [label="2 · Synthetic data\\nSMOTE · GraphSMOTE\\nCTGAN · TVAE · DiGress"];
  detect [label="3 · Detect + evaluate\\nRF · Isolation Forest · GNNs\\none evaluator, AUPRC", fillcolor="#fbd3d0"];
  attr [label="4 · Attribute\\nfeed match · actor clusters\\nATT&CK · STIX 2.1"];
  expl [label="5 · Explain\\nSubgraphX · fund flow\\nforensic reports"];
  stream [label="Stream replay\\nsliding window\\n2,000 ms budget"];
  raw -> build -> synth -> detect -> attr -> expl;
  build -> detect; detect -> stream;
}
subgraph cluster_live { label="Live demo (docker profile \\"live\\")"; fontcolor="#adbac7";
  fontname="Helvetica"; color="#57606a"; style="rounded,dashed";
  btc [label="bitcoind regtest\\nprivate chain · 1 block / 5 s", fillcolor="#fff1c2"];
  sim [label="Simulator\\nnormal traffic + traps\\nStart / Stop attack"];
  mon [label="Monitor\\nrules + trained model\\nsame attribute + explain stages", fillcolor="#fbd3d0"];
  btc -> sim [dir=both]; btc -> mon;
}
art [label="artifacts/\\nresults · reports · STIX\\nlive state + alerts", fillcolor="#d3f0d8"];
dash [label="Streamlit dashboard\\nreads artifacts only", fillcolor="#d0e1f9"];
ops [label="Ops sidecar\\nstatus · logs · Reset"];
expl -> art; stream -> art; mon -> art; art -> dash; ops -> dash [dir=both, style=dashed];
}"""

PUBLIC_PURPOSE = {
    "tx": "Train and benchmark the detectors; the test window matches Weber et al. (2019), so "
          "results compare directly with published work.",
    "wallets": "Attribution. Transaction ids are anonymised, but the wallets are real Bitcoin "
               "addresses, so they can be matched against threat feeds.",
    "feeds": "Name the actor behind a flagged wallet (sanctioned entity, ransomware family, "
             "scam site). Only Bitcoin entries with a valid checksum are used.",
}

SYNTH_ROWS = [
    ("SMOTE", "Feature rows", "Interpolates between an illicit transaction and an illicit neighbour",
     "Rebalance the Random Forest / Isolation Forest"),
    ("CTGAN · TVAE", "Feature rows", "Deep generative models of the joint feature distribution",
     "Tabular comparison for the Random Forest"),
    ("GraphSMOTE", "Graph nodes + edges", "SMOTE in a graph embedding; new nodes are wired into "
     "the graph by a learned link predictor", "Augment the GNNs (GraphSAGE)"),
    ("DiGress", "Whole subgraphs", "Discrete graph diffusion that generates laundering subgraphs "
     "of a chosen typology (peel chain, fan-out, fan-in, ...)",
     "Subgraph-contrastive and temporal GNNs"),
]


def md_table(rows: list[dict]) -> str:
    """Markdown table (wraps long text, unlike st.dataframe); '|' in cells is escaped."""
    if not rows:
        return ""
    cols = list(rows[0])
    def esc(v) -> str:
        return str(v).replace("|", "\\|").replace("\n", " ")

    out = ["| " + " | ".join(c.capitalize() for c in cols) + " |",
           "|" + "---|" * len(cols)]
    out += ["| " + " | ".join(esc(r.get(c, "")) for c in cols) + " |" for r in rows]
    return "\n".join(out)


def synth_findings(report: dict | None) -> dict | None:
    """Closest generator to real data (MMD / noise floor) and the RF ablation range."""
    if not report or not report.get("methods"):
        return None
    floor = ((report.get("noise_floor") or {}).get("feature") or {}).get("mmd") or 0
    rows = []
    for m in report["methods"]:
        f = m.get("feature") or {}
        if f.get("mmd") is None:
            continue
        rows.append({"method": m["method"], "ratio": f["mmd"] / floor if floor else None,
                     "c2st": f.get("c2st_auc"), "delta": m.get("ablation_delta")})
    if not rows:
        return None
    best = min(rows, key=lambda r: r["ratio"] if r["ratio"] is not None else float("inf"))
    deltas = [r["delta"] for r in rows if r["delta"] is not None]
    return {"closest": best["method"], "closest_ratio": best["ratio"], "closest_c2st": best["c2st"],
            "delta_min": min(deltas) if deltas else None,
            "delta_max": max(deltas) if deltas else None, "n": len(rows)}


def best_gnn(results: dict) -> tuple[str, dict] | None:
    """Highest test-AUPRC graph model (everything except the forests)."""
    gnn = {k: v for k, v in (results or {}).items()
           if v and not k.startswith(("random_forest", "isolation_forest"))
           and v.get("auprc") is not None}
    if not gnn:
        return None
    k = max(gnn, key=lambda k: gnn[k]["auprc"])
    return k, gnn[k]


def results_rows(results: dict, synth: dict | None, replay: dict | None,
                 cov: dict | None, live: dict | None) -> list[dict]:
    """One row per pipeline stage: what was measured and what it means (pure; tested)."""
    rows = []
    win = select_winner(results) if results else None
    if win:
        bid, best, _ = win
        pub = (best.get("published") or {})
        pub_f1 = pub.get("random_forest_f1") if isinstance(pub, dict) else None
        rows.append({"stage": "Detect", "result": f"{_name(bid)}: test AUPRC {best['auprc']:.3f}",
                     "meaning": "Best of {} detectors, chosen on validation data. The published "
                                "Random Forest reaches illicit F1 {}.".format(
                                    len(results), pub_f1 if isinstance(pub_f1, (int, float))
                                    else "0.796")
                                + " Every detector misses most crime after the dark-market "
                                  "shutdown (step 43): the behaviour changed (concept drift).",
                     "page": "Model comparison"})
        g = best_gnn(results)
        if g:
            rows.append({"stage": "Detect (graph models)",
                         "result": f"{_name(g[0])}: test AUPRC {g[1]['auprc']:.3f}",
                         "meaning": "The best graph neural network. On these features the "
                                    "Random Forest beats every GNN.",
                         "page": "Model comparison"})
    sf = synth_findings(synth)
    if sf:
        rows.append({"stage": "Synthetic data",
                     "result": f"{method_name(sf['closest'])}: {sf['closest_ratio']:.2f}× the "
                               "real-vs-real distance",
                     "meaning": "The closest generator is as near to held-out real data as real "
                                "data is to itself. Adding synthetic rows changed the Random "
                                f"Forest's validation AUPRC by {sf['delta_min']:+.4f} to "
                                f"{sf['delta_max']:+.4f}: no real gain, but no harm.",
                     "page": "Synthetic data"})
    if replay and replay.get("mean_latency_ms") is not None:
        rows.append({"stage": "Real time",
                     "result": f"{replay['mean_latency_ms']:.0f} ms per batch "
                               f"(budget {replay.get('latency_budget_ms', 2000):,} ms)",
                     "meaning": f"The {replay.get('events', 0):,}-transaction test period "
                                "replayed as a stream; every batch scored well inside the "
                                f"budget, raising {replay.get('total_alerts', 0)} alerts.",
                     "page": "Stream replay"})
    if cov:
        rows.append({"stage": "Attribute",
                     "result": f"{cov.get('feed_wallets_in_graph', 0)} feed-listed wallets in "
                               f"{cov.get('graph_wallets', 0):,}",
                     "meaning": f"{cov.get('attributed_clusters', 0)} named actors found. The "
                                "feeds are mostly newer than the dataset, so attribution is "
                                "shown in full on the live chain.",
                     "page": "Threat feeds"})
    m = (live or {}).get("metrics") or {}
    if m.get("precision") is not None:
        rows.append({"stage": "Live chain",
                     "result": f"precision {_share(m['precision'])} · recall "
                               f"{_share(m.get('recall'))}",
                     "meaning": f"{live.get('alerts', 0)} alerts over {live.get('height', 0)} "
                                "blocks, checked against the simulator's answer key.",
                     "page": "Live chain"})
    return rows


def _link(st, label: str, text: str) -> None:
    page = _page_ref(label)
    if page is not None:
        st.page_link(page, label=text, icon=":material/arrow_forward:")


def about() -> None:
    st = _st()
    st.header("About the project")
    st.caption("ICT3214 Security Analytics · Blockchain Forensics Pipeline · "
               "Detect → Attribute → Explain on the Bitcoin transaction graph")

    # ---------------- aim ----------------
    st.subheader("Aim", anchor="aim")
    st.markdown(
        "Criminals launder money through Bitcoin by moving it through chains of addresses until "
        "it reaches an exchange. This project builds an **explainable, reproducible pipeline** "
        "that turns a model's risk score into **evidence an investigator can act on**.")
    c = st.columns(3)
    for col, (title, body) in zip(c, (
            ("1 · Detect", "Score every transaction for money laundering with classical ML and "
                           "graph neural networks, under heavy class imbalance."),
            ("2 · Attribute", "Match flagged wallets against threat-intelligence feeds to name "
                              "who is behind them; map to MITRE ATT&CK and export STIX 2.1."),
            ("3 · Explain", "Show why something was flagged and where the money went: "
                            "explanation subgraph, fund-flow trace and a forensic report."))):
        with col.container(border=True):
            st.markdown(f"**{title}**")
            st.caption(body)
    st.markdown("On top of that: **synthetic data** for the rare illicit class, a **real-time "
                "stream scorer**, and a **live Bitcoin demo** where the whole loop runs on blocks "
                "as they are mined.")

    # ---------------- data ----------------
    st.subheader("The datasets and what each is for", anchor="datasets")
    dr = load_data_report()
    g = (dr or {}).get("graph") or {}
    lc = label_counts(dr)
    cov = load_coverage() or {}
    st.markdown("**Public data**")
    public = [
        {"dataset": "Elliptic++ transactions",
         "size": (f"{g['num_nodes']:,} transactions · {g['num_edges']:,} payment links · "
                  "49 two-week time steps" if g.get("num_nodes") else
                  "203,769 transactions · 49 time steps"),
         "labels": (f"{lc.get('illicit', 0):,} illicit · {lc.get('licit', 0):,} licit · "
                    f"{lc.get('unknown', 0):,} unknown" if lc else "-"),
         "used for": PUBLIC_PURPOSE["tx"]},
        {"dataset": "Elliptic++ wallets (actors)",
         "size": f"{cov.get('graph_wallets', 822942):,} wallet addresses",
         "labels": "14,266 illicit · 251,088 licit", "used for": PUBLIC_PURPOSE["wallets"]},
        {"dataset": "CTI feeds: OFAC SDN · Ransomwhere · CryptoScamDB",
         "size": "sanctioned, ransom and scam addresses", "labels": "named actor per address",
         "used for": PUBLIC_PURPOSE["feeds"]},
    ]
    st.markdown(md_table(public))

    st.markdown("**Synthetic and simulated data**")
    sr = load_synth_report() or {}
    before = sr.get("train_counts_before") or {}
    st.caption("Illicit transactions are rare"
               + (f" ({before.get('illicit', 0):,} illicit vs {before.get('licit', 0):,} licit "
                  "in the training split)" if before else "")
               + ", so the team generated extra illicit **training** examples at three levels. "
                 "Synthetic rows go into the training split only and are flagged SYNTHETIC; "
                 "validation and test stay 100% real.")
    rows = [{"generator": n, "creates": k, "how": h, "used for": u} for n, k, h, u in SYNTH_ROWS]
    cm = load_chain_model()
    rows.append({"generator": "Live-chain simulator", "creates": "Labelled address snapshots",
                 "how": (f"{cm.get('campaigns', 20)} simulated ransomware campaigns on a private "
                         f"chain: {cm.get('snapshots', 0):,} snapshots" if cm else
                         "Simulated ransomware campaigns on a private chain"),
                 "used for": "Train the live detector: Elliptic's anonymised features can't be "
                             "computed from raw blocks, so the live model learns from these"})
    st.markdown(md_table(rows))

    # ---------------- architecture ----------------
    st.subheader("System architecture", anchor="architecture")
    st.caption("One Python package and one Docker image. The batch pipeline writes artifacts; "
               "the live demo reuses the same attribute and explain stages on a private Bitcoin "
               "chain; the dashboard only reads artifacts, so it never trains or scores.")
    st.graphviz_chart(ARCH_DOT, use_container_width=True)

    # ---------------- preprocessing ----------------
    st.subheader("How the data is prepared, and why", anchor="preprocessing")
    left, right = st.columns(2, gap="medium")
    with left.container(border=True):
        st.markdown("**Public data (`scripts/build_data.py`)**")
        st.markdown(
            "1. Nodes get contiguous ids; edges are directed payment flows, deduplicated, with "
            "no self-loops (the wallet graph lost 45,981 self-loops and 47,346 duplicates).\n"
            "2. Labels: illicit = 1, licit = 0, unknown = −1. Unknown nodes stay in the graph "
            "for message passing but never reach a loss or a metric.\n"
            "3. Scaling and imputation are fitted on the **training window only**.\n"
            "4. Feed addresses are canonicalised and checksum-validated before matching.\n"
            "5. `--verify` rebuilds twice and fails unless the output is byte-identical.")
        splits = ((dr or {}).get("split") or {}).get("splits") or {}
        if splits:
            st.dataframe([{"split": n.title() if n != "val" else "Validation",
                           "time steps": "{}–{}".format(*s["time_steps"]),
                           "labelled": f"{s['num_nodes']:,}",
                           "illicit : licit": s["illicit_to_licit"]}
                          for n, s in splits.items() if n in ("train", "val", "test")],
                         hide_index=True, use_container_width=True)
        st.info("**Why split by time?** Models learn from earlier weeks and are graded on later "
                "ones, as in real use, so nothing leaks from the future. The test window "
                "matches Weber et al., so the results compare with published work.",
                icon=":material/schedule:")
    with right.container(border=True):
        st.markdown("**Synthetic data (`scripts/run_synth.py`)**")
        st.markdown(
            "1. Each generator is fitted on **training-split illicit rows only**.\n"
            + (f"2. It generates {sr.get('n_synthetic_illicit', 0):,} illicit rows, moving "
               f"training to 1 : {round(1 / sr['target_ratio'])} illicit : licit.\n"
               if sr.get("target_ratio") else "2. It generates extra illicit rows for training.\n")
            + (f"3. {sr.get('holdout_real_illicit', 0):,} real illicit nodes are held out and "
               "used as the reference.\n" if sr else "3. Real illicit nodes are held out.\n")
            + "4. Synthetic vs held-out real data are compared with **MMD**, **Wasserstein-1** "
              "and a **classifier two-sample test**, on features and on graph structure.\n"
              "5. Every number is shown next to the **real-vs-real noise floor**.")
        st.info("**Why validate statistically?** Looking at plots proves nothing. If synthetic "
                "data is as close to held-out real data as real data is to itself, it is "
                "realistic; a two-sample test of 0.5 means a classifier can't tell them apart.",
                icon=":material/science:")

    # ---------------- analysis ----------------
    st.subheader("How the analysis works, and why", anchor="analysis")
    c = st.columns(3, gap="small")
    blocks = (
        ("Compare detectors fairly",
         "Random Forest, Isolation Forest and seven graph neural networks are scored by **one "
         "evaluator** on **identical temporal splits**."),
        ("Pick the right metric",
         "**AUPRC** on the illicit class: with 1 illicit per 9 licit, accuracy and ROC-AUC are "
         "dominated by easy licit cases. Precision and recall are also reported at the top 1–5% "
         "of scores: what an analyst can review."),
        ("Never tune on the test set",
         "The winner is chosen on **validation** AUPRC; test numbers are only reported. Top "
         "alerts then go to attribution and explanation, and the test period is replayed as a "
         "stream to check real-time speed."))
    for col, (t, b) in zip(c, blocks):
        with col.container(border=True):
            st.markdown(f"**{t}**")
            st.markdown(b)

    # ---------------- results ----------------
    st.subheader("Results at a glance", anchor="results")
    res = results_rows(load_results(), sr or None, load(f"{ARTIFACTS}/stream/replay.json"),
                       cov or None, load(f"{ARTIFACTS}/live/state.json"))
    if not res:
        st.info("No results yet: run `scripts/demo.py` (the start script does it).")
    for r in res:
        with st.container(border=True):
            a, b = st.columns([1, 2.4], vertical_alignment="center")
            a.markdown(f"**{r['stage']}**  \n{r['result']}")
            with b:
                st.markdown(r["meaning"])
                _link(st, r["page"], f"Details: {r['page']}")

    # ---------------- live ----------------
    st.subheader("The live demo", anchor="live")
    st.markdown(
        "A private Bitcoin network runs on this machine. A simulator sends normal payments and, "
        "on **Start attack**, a simulated ransomware gang launders its ransom through a peel "
        "chain, mule accounts and an exchange. The monitor scores every new block with the "
        "same pipeline, and because the simulator knows the real attacker addresses, "
        "precision and recall are measured live. **Stop attack** ends a campaign.")
    _link(st, "Live chain", "Open the live chain")
