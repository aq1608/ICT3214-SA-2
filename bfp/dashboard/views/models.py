"""Model comparison page: every detector, validation vs test, per-step results, PR curves."""
from __future__ import annotations

from ..common import (
    ARTIFACTS, UNSUPERVISED, _best_operating_point, _guide, _name, _st, load_curves,
    load_real_baseline, load_results, select_winner,
)


HOW_MODELS = """
**What is compared.** Every detector: the Random Forest (plain, and tuned on validation with
recency weighting), Isolation Forest, GraphSAGE, the Temporal and Subgraph-contrastive GNNs, and
GCN and GATv2 (each also trained with a sliding window, as in Chia et al. 2026). Each is first
trained on time steps 1-29 and compared on the
validation steps 30-34 (that is how the ★ selected detector is chosen). Each is then refit on
steps 1-34 with the settings validation chose, as in the original Elliptic paper, and reported on
the test steps 35-49. The test set is never used to choose anything: choosing on it would make
the test score look better than it really is. The line under the page title says what data the
models were trained on.

**Bar chart.** Blue = AUPRC (quality over every threshold), orange = best F1 (quality at the
single best threshold). Longer bars are better; 1.0 is perfect. Dashed lines are the F1 scores
published in the original Elliptic paper (Weber et al. 2019), so you can check our models against
published work.

**Table.**
- *at threshold pct*: where the cut-off sits. 95 means "flag the top 5% of scores".
- *Precision*: of the flagged transactions, the share that really were illicit.
- *Recall*: of all illicit transactions, the share that were flagged.
- *Val AUPRC* picks the detector; *Test AUPRC* is the honest score, reported only.

Isolation Forest never sees labels (it only looks for "unusual"), so a low score is expected; it is
a baseline.

**Line chart.** What happens as the cut-off moves. Further right = fewer transactions flagged:
precision usually rises (fewer false alarms) while recall falls (more crime missed). Switch
between F1, Precision and Recall with the buttons.

**Precision-recall curves.** The same trade-off over every possible cut-off; the area under each
line is its AUPRC. **Confusion matrix**: at the operating threshold, how many illicit transactions
were caught or missed, and how many licit ones were wrongly flagged.
"""


def feature_ablation_rows(base: dict, extra: dict) -> list[dict]:
    """Per detector: test / validation AUPRC on the standard features vs with the
    Elliptic++ extras, and the change. Only detectors present in both runs."""
    rows = []
    for mid, r in base.items():
        e = extra.get(mid)
        if e is None:
            continue
        rows.append({"model": mid,
                     "test AUPRC (165 features)": r.get("auprc"),
                     "test AUPRC (182 features)": e.get("auprc"),
                     "Δ test AUPRC": (e.get("auprc") or 0.0) - (r.get("auprc") or 0.0),
                     "val AUPRC (165)": r.get("val_auprc"),
                     "val AUPRC (182)": e.get("val_auprc")})
    return rows


def _feature_ablation(st, results: dict) -> None:
    """Ablation: do Elliptic++'s 17 de-anonymised features help? (results_features_all/)"""
    import altair as alt
    import pandas as pd

    extra = load_results(f"{ARTIFACTS}/results_features_all")
    rows = feature_ablation_rows(results, extra)
    if not rows:
        return
    st.subheader("Do Elliptic++'s 17 extra features help?")
    df = pd.DataFrame(rows)
    df["model"] = df["model"].map(_name)
    long = df.melt(id_vars="model",
                   value_vars=["test AUPRC (165 features)", "test AUPRC (182 features)"],
                   var_name="Features", value_name="Test AUPRC")
    chart = alt.Chart(long).mark_bar().encode(
        y=alt.Y("model:N", title=None, sort=list(df["model"]), axis=alt.Axis(labelLimit=260)),
        yOffset="Features:N",
        x=alt.X("Test AUPRC:Q", scale=alt.Scale(domain=[0, 1])),
        color=alt.Color("Features:N", scale=alt.Scale(range=["#539bf5", "#986ee2"])),
        tooltip=["model", "Features", alt.Tooltip("Test AUPRC:Q", format=".4f")])
    st.altair_chart(chart.properties(height=52 * len(df)), use_container_width=True)
    best, worst = df.loc[df["Δ test AUPRC"].idxmax()], df.loc[df["Δ test AUPRC"].idxmin()]
    st.caption(
        "The results above use the 165 features of the original Elliptic release, so they "
        "compare like for like with published work. Elliptic++ adds 17 de-anonymised features "
        "(BTC amounts, fees, size, address counts); every detector was retrained with them. "
        f"Largest gain: **{best['model']}** ({best['Δ test AUPRC']:+.3f}); largest loss: "
        f"**{worst['model']}** ({worst['Δ test AUPRC']:+.3f}). More features are not "
        "automatically better. One possible reason for a loss, not tested here: raw amounts "
        "and fees shift over time, so values learned in training can mean something else in "
        "the test period.")
    with st.expander("All numbers"):
        fmt = st.column_config.NumberColumn(format="%.4f")
        st.dataframe(df, hide_index=True, use_container_width=True, column_config={
            **{c: fmt for c in df.columns if c not in ("model", "Δ test AUPRC")},
            "Δ test AUPRC": st.column_config.NumberColumn(format="%+.4f")})


def per_step_rows(results: dict) -> list[dict]:
    """Long table of per-test-step metrics at each model's own threshold."""
    rows = []
    for mid, r in results.items():
        for s in r.get("per_step") or []:
            rows.append({"model": mid, "step": int(s["step"]), "F1": s.get("f1"),
                         "Recall": s.get("recall"), "Precision": s.get("precision"),
                         "illicit": s.get("n_illicit"), "caught": s.get("tp"),
                         "false alarms": s.get("fp")})
    return rows


def per_period_rows(results: dict) -> list[dict]:
    """Per model: illicit F1 at its threshold before / after the shutdown and at step 49."""
    rows = []
    for mid, r in results.items():
        pp = r.get("per_period") or {}
        if not pp:
            continue
        row = {"model": mid}
        for name, label in (("35-42", "Steps 35-42"), ("43-49", "Steps 43-49"),
                            ("49", "Step 49 only")):
            p = pp.get(name) or {}
            row[f"{label} F1"] = p.get("f1")
            row[f"{label} caught"] = (f"{p['tp']}/{p['n_illicit']}" if p else None)
        rows.append(row)
    return rows


def _per_step(st, results: dict) -> None:
    """How each detector holds up step by step through the test period."""
    import altair as alt
    import pandas as pd

    rows = per_step_rows(results)
    if not rows:
        return
    st.subheader("Step by step through the test period")
    df = pd.DataFrame(rows)
    df = df[~df["model"].isin(UNSUPERVISED)]
    df["Model"] = df["model"].map(_name)
    metric = st.segmented_control("Per-step metric", ["F1", "Recall", "Precision"],
                                  default="Recall", key="step_metric") or "Recall"
    line = alt.Chart(df).mark_line(point=True).encode(
        x=alt.X("step:O", title="Time step"),
        y=alt.Y(f"{metric}:Q", scale=alt.Scale(domain=[0, 1])),
        color="Model:N",
        tooltip=["Model", "step", alt.Tooltip(f"{metric}:Q", format=".3f"), "illicit",
                 "caught", "false alarms"])
    shutdown = alt.Chart(pd.DataFrame({"step": [43]})).mark_rule(
        strokeDash=[4, 4], color="#adbac7").encode(x="step:O")
    st.altair_chart((line + shutdown).properties(height=300), use_container_width=True)
    st.caption("Each detector at its own threshold, one point per test step. Dashed line: the "
               "dark-market shutdown (step 43), after which every detector misses most illicit "
               "transactions.")
    pr = per_period_rows(results)
    if pr:
        pdf = pd.DataFrame(pr)
        pdf["model"] = pdf["model"].map(_name)
        st.dataframe(pdf, hide_index=True, use_container_width=True, column_config={
            c: st.column_config.NumberColumn(format="%.3f") for c in pdf.columns
            if c.endswith(" F1")})
        st.caption("*Step 49 only* is the whole test set in Chia et al. (2026), who report GATv2 "
                   "F1 0.84 there. That paper's three models were not tested on the same "
                   "transactions, and step 49 has few illicit transactions, so compare with care. "
                   "Steps 35-49 match Weber et al. (2019).")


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
    data_note = next((r.get("training_data") for r in results.values()
                      if r.get("training_data")), None)
    refit = any(r.get("refit_train_val") for r in results.values())
    st.caption(f"Training data: {data_note or 'real data only'}. "
               + ("Validation AUPRC is from the models fitted on steps 1-29; test results are "
                  "from the same models refit on steps 1-34." if refit else
                  "Models fitted on steps 1-29 only (no refit before the test)."))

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
    })
    gap = [(_name(m), r["val_auprc"] - r.get("auprc", 0.0)) for m, r in results.items()
           if r.get("val_auprc") is not None and m not in UNSUPERVISED]
    if gap:
        worst = max(gap, key=lambda kv: kv[1])
        st.caption("Every detector scores lower on test than on validation "
                   f"(largest drop: {worst[0]}, {worst[1]:.2f} AUPRC). The test period includes "
                   "the dark-market shutdown at step 43, after which illicit behaviour changes; "
                   "Stream replay shows the drop step by step. Scoring speed is on that page "
                   "too.")
    if any(m in results for m in UNSUPERVISED):
        st.caption("Isolation Forest is an unsupervised anomaly baseline (no labels "
                   "used in training), so its low AUPRC is expected.")

    # results_features_all/ is a real-data, train-only run: compare like with like
    _feature_ablation(st, load_real_baseline() or results)

    _per_step(st, results)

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
