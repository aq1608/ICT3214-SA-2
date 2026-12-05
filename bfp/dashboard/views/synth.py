"""Synthetic-data validation page: generator quality and whether augmentation helps."""
from __future__ import annotations

import glob
import os
import re

from ..common import (
    ARTIFACTS, _guide, _name, _st, load_real_baseline, load_results, load_synth_report,
    method_name, pass_mark,
)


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
- *Δ probe AUPRC*: a quick first check with one fixed Random Forest on validation data.
  It is not the final answer: the **Recommendation** and the chart at the bottom retrain every
  real detector with the fakes and score it on the real test split. Positive = it helped,
  negative = it hurt.
- *Synthetic edges / Fit (s)*: fake links created, and training time.

**Subgraph quality** (DiGress, which creates whole small graphs): validity = well formed,
uniqueness = not duplicates of each other, novelty = not copies of real ones, typology match =
shaped like a known laundering pattern. The bars count subgraphs per pattern.

**Distribution plots**: real vs fake feature distributions overlaid; closer shapes are better.
"""


def synthetic_validation() -> None:
    """Real-vs-synthetic distribution quality (Requirements 3.5, 3.6)."""
    st = _st()
    st.header("Synthetic data")
    rep = load_synth_report()
    if rep is None:
        st.warning("Stage unavailable: no `artifacts/synth/validation_report.json`.")
        return
    import pandas as pd

    # The verdict comes from the full study: every detector retrained on each augmented
    # graph and scored on the real TEST split. The validation report's ablation_delta is
    # only a quick Random-Forest probe on validation data, so it is shown as a side note.
    real, aug = load_real_baseline() or load_results(), load_augmented_results()
    findings = augmentation_findings(real, aug)
    summ = augmentation_summary(findings)
    if summ is None:
        deltas = [(m.get("method"), m.get("ablation_delta")) for m in rep.get("methods", [])
                  if m.get("ablation_delta") is not None]
        if deltas:
            bm, bd = max(deltas, key=lambda kv: kv[1])
            summ = (f"Full retraining not measured yet. In the quick Random-Forest probe on "
                    f"validation data, the best generator was {method_name(bm)} "
                    f"(**{bd:+.4f} AUPRC**).")
    _guide(st, HOW_SYNTH, summ)

    if findings:
        st.subheader("Recommendation (measured on the test split)")
        for f in findings:
            st.markdown("- " + finding_line(f))
        st.caption("Δ = test AUPRC with the synthetic examples added to training minus test "
                   "AUPRC on real data only (both trained on steps 1-29, no refit). The headline "
                   "results on Model comparison use the SMOTE-augmented graph for every detector "
                   "(`detect.train_graph` in configs/default.yaml).")
    recs = rep.get("recommendation") or []
    if recs:
        with st.expander("First-signal advice from the generator run (Random-Forest probe on "
                         "validation data, before the full retraining above)"):
            for line in recs:  # older reports prefix each line with its audience; the reader only needs the advice
                st.markdown("- " + re.sub(r"^Members? [\d &]+ - ", "", line))

    thr = rep.get("thresholds") or {}
    nf = (rep.get("noise_floor") or {}).get("feature") or {}
    st.subheader("Generator comparison")
    st.caption(
        f"Pass thresholds: MMD ≤ {thr.get('mmd_max', '?')}, Wasserstein-1 ≤ "
        f"{thr.get('wasserstein_max', '?')}. Real-vs-real noise floor: C2ST "
        f"{nf.get('c2st_auc', float('nan')):.3f}, MMD {nf.get('mmd', float('nan')):.3f}, "
        f"W1 {nf.get('w1', float('nan')):.3f}. C2ST AUC near 0.5 means the classifier "
        f"can't tell synthetic from real. *Δ probe AUPRC* is a quick Random-Forest check on "
        f"validation data (baseline without synthetic data: "
        f"{rep.get('ablation_baseline_val_auprc', float('nan')):.4f}); the full test-set "
        f"result per detector is in the recommendation above and the chart below.")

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
            "Δ probe AUPRC": m.get("ablation_delta"),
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
        "Δ probe AUPRC": num(format="%+.4f", help="Quick check only: a fixed Random Forest's "
                             "validation AUPRC with vs without this generator's data. The "
                             "full test-set effect per detector is shown above"),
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


#: |Δ test AUPRC| below this is reported as "no meaningful difference"
NEGLIGIBLE = 0.005


def augmentation_findings(real: dict, aug: dict[str, dict]) -> list[dict]:
    """Per supervised detector: the best and worst generator by Δ test AUPRC vs real only.

    Isolation Forest is skipped: it is unsupervised, so labelled synthetic rows cannot help
    it. Sorted by best gain, largest first.
    """
    out = []
    for mid, r in real.items():
        if mid == "isolation_forest" or r.get("auprc") is None:
            continue
        deltas = {gen: res[mid]["auprc"] - r["auprc"] for gen, res in aug.items()
                  if res.get(mid) and res[mid].get("auprc") is not None}
        if not deltas:
            continue
        best = max(deltas, key=deltas.get)
        worst = min(deltas, key=deltas.get)
        out.append({"model": mid, "real_auprc": r["auprc"], "best": best,
                    "best_delta": deltas[best], "worst": worst, "worst_delta": deltas[worst],
                    "n_helped": sum(d > NEGLIGIBLE for d in deltas.values()),
                    "n_generators": len(deltas)})
    return sorted(out, key=lambda f: -f["best_delta"])


def finding_line(f: dict) -> str:
    name, n = _name(f["model"]), f["n_generators"]
    if f["best_delta"] > NEGLIGIBLE:
        return (f"**{name}**: use **{method_name(f['best'])}** ({f['best_delta']:+.3f} test "
                f"AUPRC over real data only, {f['real_auprc']:.3f}); {f['n_helped']} of {n} "
                f"generators help it.")
    if f["best_delta"] < -NEGLIGIBLE:
        return (f"**{name}**: train on **real data only**: every generator lowers its test "
                f"AUPRC ({f['worst_delta']:+.3f} to {f['best_delta']:+.3f}).")
    return (f"**{name}**: synthetic data makes no meaningful difference (best "
            f"{method_name(f['best'])}, {f['best_delta']:+.3f}).")


def augmentation_summary(findings: list[dict]) -> str | None:
    if not findings:
        return None
    top = findings[0]
    if top["best_delta"] <= NEGLIGIBLE:
        return ("Retrained on synthetic illicit examples and scored on the real test data, no "
                "detector improves meaningfully.")
    hurt = [f for f in findings if f["best_delta"] < -NEGLIGIBLE]
    s = (f"Retrained with synthetic illicit examples and scored on the real test data, "
         f"**{_name(top['model'])} gains most with {method_name(top['best'])} "
         f"({top['best_delta']:+.3f} AUPRC)**.")
    if hurt:
        s += (" " + ", ".join(_name(f["model"]) for f in hurt)
              + (" is" if len(hurt) == 1 else " are") + " better off with real data only.")
    return s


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
    # the augmented runs are train-only (no refit), so compare with the real-data run made
    # the same way; fall back to results/ when results_real/ has not been built
    real, aug = load_real_baseline() or load_results(), load_augmented_results()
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
            "data only; validation and test stay 100% real, so the bars are directly comparable "
            "(all trained on steps 1-29, no refit). Model comparison says which training data "
            "and protocol the headline results use. "
            f"Biggest gain: **{best['model']} {best['training data']}** "
            f"({best['Δ test AUPRC']:+.3f} AUPRC); biggest loss: **{worst['model']} "
            f"{worst['training data']}** ({worst['Δ test AUPRC']:+.3f}).")
    with st.expander("All numbers"):
        st.dataframe(df, hide_index=True, use_container_width=True, column_config={
            "test AUPRC": st.column_config.NumberColumn(format="%.4f"),
            "val AUPRC": st.column_config.NumberColumn(format="%.4f"),
            "Δ test AUPRC": st.column_config.NumberColumn(format="%+.4f")})
