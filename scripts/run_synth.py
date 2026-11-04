"""Member 2 - generate, validate and publish augmented training sets.

    python scripts/run_synth.py                         # all methods in configs/default.yaml
    python scripts/run_synth.py --methods smote digress --artifacts artifacts
    python scripts/run_synth.py --amlworld data/raw/amlworld/HI-Small_Trans.csv   # + simulator stats

Reads Member 1's ``artifacts/graph`` + ``artifacts/splits``. For every method:

1. hold out ``holdout_frac`` of the REAL train-illicit nodes (their labels are masked
   for fitting, so the generator never sees them) -> honest validation set;
2. fit on ``train_view`` (val/test labels masked) and generate enough synthetic
   illicit nodes to reach ``target_ratio`` (illicit:licit) in train;
3. validate - feature space: MMD / W1 vs held-out real illicit rows + a classifier
   two-sample test (C2ST AUC, 0.5 = indistinguishable); structure: MMD / W1 on degree
   and clustering-coefficient distributions vs held-out real illicit nodes (GraphSMOTE)
   or held-out real laundering subgraphs (DiGress); always next to the real-vs-real
   noise floor;
4. write ``artifacts/synth/<method>/graph`` + ``splits`` (same on-disk format as
   Member 1, synthetic rows stamped SYNTHETIC, train-only) so Members 3/4 just point
   their loaders at it;
5. quick ablation: RandomForest on [x, mean-neighbour x] -> val AUPRC (illicit) with vs
   without augmentation. A first signal only - Members 3/4 confirm with their models.

Outputs ``artifacts/synth/validation_report.{json,md}`` and ``artifacts/synth/plots/*.png``.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings

import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bfp.contracts import GraphArtifacts, SplitAssignment  # noqa: E402
from bfp.data import io as dio  # noqa: E402
from bfp.synth import (  # noqa: E402
    CtganGenerator,
    DiGressGenerator,
    DistributionValidatorImpl,
    GraphSmoteGenerator,
    SmoteGenerator,
    TvaeGenerator,
    merge,
    n_for_ratio,
    train_view,
)
from bfp.synth.validate import clustering_sequence, degree_sequence, graph_stat_samples  # noqa: E402

REAL_C, SYN_C = "#2a78d6", "#eb6834"   # categorical slots 1-2 (dataviz reference palette)
TABULAR = {"smote", "ctgan", "tvae"}


def make_generator(name: str, cfg: dict, seed: int, holdout: float):
    c = dict(cfg.get(name, {}) or {})
    if name == "smote":
        return SmoteGenerator(seed=seed, **c)
    if name == "graphsmote":
        return GraphSmoteGenerator(seed=seed, **c)
    if name == "ctgan":
        return CtganGenerator(seed=seed, **c)
    if name == "tvae":
        return TvaeGenerator(seed=seed, **c)
    if name == "digress":
        if "hidden" in c:
            c["hidden"] = tuple(c["hidden"])
        return DiGressGenerator(seed=seed, holdout_frac=holdout, **c)
    raise ValueError(name)


def mask_labels(g: GraphArtifacts, nodes: np.ndarray) -> GraphArtifacts:
    y = g.labels.copy()
    y[nodes] = -1
    return GraphArtifacts(g.edge_index, g.node_features, g.time_step, y, g.node_ids, g.provenance)


def c2st_auc(real: np.ndarray, syn: np.ndarray, seed: int) -> float:
    """Classifier two-sample test: CV ROC-AUC of logistic regression real-vs-synthetic."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_score

    m = min(len(real), len(syn), 2000)
    if m < 10:
        return float("nan")
    rng = np.random.default_rng(seed)
    a = real[rng.choice(len(real), m, replace=False)]
    b = syn[rng.choice(len(syn), m, replace=False)]
    X = np.vstack([a, b])
    y = np.r_[np.zeros(m), np.ones(m)]
    s = cross_val_score(LogisticRegression(max_iter=2000), X, y, cv=5, scoring="roc_auc")
    return float(s.mean())


def nbr_mean_features(g: GraphArtifacts) -> np.ndarray:
    import scipy.sparse as sp

    n = g.num_nodes
    ei = g.edge_index
    A = sp.coo_matrix((np.ones(ei.shape[1]), (ei[0], ei[1])), shape=(n, n)).tocsr()
    A = ((A + A.T) > 0).astype(np.float64)
    deg = np.maximum(np.asarray(A.sum(1)).ravel(), 1)
    return np.hstack([g.node_features, (A @ g.node_features) / deg[:, None]])


def rf_val_auprc(g: GraphArtifacts, s: SplitAssignment, seed: int) -> float:
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import average_precision_score

    X = nbr_mean_features(g)
    tr, va = s.train_nodes, s.val_nodes
    clf = RandomForestClassifier(n_estimators=200, class_weight="balanced", n_jobs=-1,
                                 random_state=seed).fit(X[tr], g.labels[tr])
    return float(average_precision_score(g.labels[va] == 1, clf.predict_proba(X[va])[:, 1]))


def plot_structure(name: str, real: dict, syn: dict, path: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    for ax, key, title in ((axes[0], "degree", "Node degree"),
                           (axes[1], "clustering", "Clustering coefficient")):
        r, sy = real[key], syn[key]
        hi = max(r.max(initial=0), sy.max(initial=0))
        bins = np.arange(0, hi + 2) - 0.5 if key == "degree" else np.linspace(0, 1, 21)
        ax.hist(r, bins=bins, density=True, histtype="step", lw=2, color=REAL_C, label="Real (held-out)")
        ax.hist(sy, bins=bins, density=True, histtype="step", lw=2, color=SYN_C, label=f"Synthetic ({name})")
        ax.set_title(title, fontsize=10, loc="left")
        ax.set_ylabel("Density", fontsize=9)
        ax.grid(axis="y", color="#e6e6e3", lw=0.8)
        ax.set_axisbelow(True)
        for sp_ in ("top", "right"):
            ax.spines[sp_].set_visible(False)
        ax.tick_params(labelsize=8)
    axes[1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_feature_mmd(rows: list[dict], floor: float, path: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 3))
    names = [r["method"] for r in rows]
    vals = [r["feature"]["mmd"] for r in rows]
    ax.bar(names, vals, color=REAL_C, width=0.55)
    ax.axhline(floor, color="#6b6b66", lw=1.5, ls="--", label=f"Real-vs-real floor ({floor:.3f})")
    ax.set_ylabel("Feature MMD vs held-out real", fontsize=9)
    ax.set_title("Feature-space distance by method (lower is better)", fontsize=10, loc="left")
    ax.grid(axis="y", color="#e6e6e3", lw=0.8)
    ax.set_axisbelow(True)
    for sp_ in ("top", "right"):
        ax.spines[sp_].set_visible(False)
    ax.tick_params(labelsize=8)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description="Synthetic data generation + validation (Member 2)")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--artifacts", default=None, help="Member 1 output dir (default data.out_dir)")
    ap.add_argument("--methods", nargs="*", default=None)
    ap.add_argument("--no-save", action="store_true", help="skip writing augmented graphs")
    ap.add_argument("--no-ablation", action="store_true")
    ap.add_argument("--amlworld", default=None, help="IBM AMLworld *_Trans.csv (optional)")
    ap.add_argument("--amlsim", default=None, help="AMLSim output dir (optional)")
    a = ap.parse_args()
    warnings.filterwarnings("ignore")

    with open(a.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    sc = cfg.get("synth", {})
    seed = int(cfg.get("seed", 42))
    art = a.artifacts or cfg.get("data", {}).get("out_dir", "artifacts")
    out = os.path.join(art, "synth")
    os.makedirs(os.path.join(out, "plots"), exist_ok=True)
    methods = a.methods or sc.get("methods", ["smote", "graphsmote", "ctgan", "tvae", "digress"])
    mmd_max, w1_max = float(sc.get("mmd_max", 0.1)), float(sc.get("wasserstein_max", 0.1))
    hold = float(sc.get("holdout_frac", 0.2))
    val = DistributionValidatorImpl(seed=seed)

    g = dio.load_graph(os.path.join(art, "graph"))
    s = dio.load_split(os.path.join(art, "splits"))
    keys = dio.load_node_map(os.path.join(art, "graph"))["raw_id"].astype(str).tolist()
    names = dio.load_feature_names(os.path.join(art, "graph"))

    rng = np.random.default_rng(seed)
    tr_ill = s.train_nodes[g.labels[s.train_nodes] == 1]
    perm = rng.permutation(tr_ill)
    n_h = max(int(round(hold * len(perm))), 2)
    hold_ids, fit_ids = np.sort(perm[:n_h]), np.sort(perm[n_h:])
    fit_view = mask_labels(train_view(g, s), hold_ids)

    # standardise features with train statistics for feature-space distances
    mu = g.node_features[s.train_nodes].mean(0)
    sd = np.maximum(g.node_features[s.train_nodes].std(0), 1e-6)
    z = lambda X: (X - mu) / sd  # noqa: E731
    X_hold, X_fit = z(g.node_features[hold_ids]), z(g.node_features[fit_ids])
    floor_feat = {"mmd": val.mmd(X_fit, X_hold), "w1": val.wasserstein1(X_fit, X_hold),
                  "c2st_auc": c2st_auc(X_hold, X_fit, seed)}
    real_struct = {"degree": degree_sequence(g, hold_ids).astype(float),
                   "clustering": clustering_sequence(g, hold_ids)}
    fit_struct = {"degree": degree_sequence(g, fit_ids).astype(float),
                  "clustering": clustering_sequence(g, fit_ids)}
    floor_struct = {k: val.compare(real_struct[k], fit_struct[k]) for k in ("degree", "clustering")}

    n_need = n_for_ratio(g, s, float(sc.get("target_ratio", 1 / 3)))
    tr_counts = {"illicit": int((g.labels[s.train_nodes] == 1).sum()),
                 "licit": int((g.labels[s.train_nodes] == 0).sum())}
    print(f"[synth] train illicit:licit = {tr_counts['illicit']}:{tr_counts['licit']}; "
          f"generating {n_need} synthetic illicit nodes per method (target "
          f"1:{1 / float(sc.get('target_ratio', 1 / 3)):.0f}); holdout {len(hold_ids)} real illicit")

    report = {"seed": seed, "target_ratio": sc.get("target_ratio"), "n_synthetic_illicit": n_need,
              "train_counts_before": tr_counts, "holdout_real_illicit": int(len(hold_ids)),
              "thresholds": {"mmd_max": mmd_max, "wasserstein_max": w1_max},
              "noise_floor": {"feature": floor_feat, "structure": floor_struct}, "methods": []}
    if not a.no_ablation:
        report["ablation_baseline_val_auprc"] = rf_val_auprc(g, s, seed)
        print(f"[ablation] baseline RF(x, nbr-mean x) val AUPRC = {report['ablation_baseline_val_auprc']:.4f}")

    for name in methods:
        gen = make_generator(name, sc, seed, hold)
        t0 = time.time()
        gen.fit(fit_view)
        t_fit = time.time() - t0
        n_gen = n_need
        if name == "digress":  # DiGress emits whole subgraphs; size so the illicit count ~ n_need
            n_gen = int(np.ceil(n_need / max(gen.illicit_fraction, 1e-3)))
        t0 = time.time()
        syn = gen.generate(n_gen)
        t_gen = time.time() - t0
        aug_g, aug_s = merge(g, s, syn, gen.last_bridge_edges)
        syn_ids = np.arange(g.num_nodes, aug_g.num_nodes)
        syn_ill = syn_ids[syn.labels == 1]
        row = {"method": name, "fit_seconds": round(t_fit, 2), "generate_seconds": round(t_gen, 2),
               "n_generated": int(syn.num_nodes), "n_generated_illicit": int(len(syn_ill)),
               "synthetic_edges": int(syn.num_edges + gen.last_bridge_edges.shape[1])}
        Xs = z(syn.node_features[syn.labels == 1])
        row["feature"] = {**val.compare(X_hold, Xs, mmd_max, w1_max), "c2st_auc": c2st_auc(X_hold, Xs, seed)}
        if name in TABULAR:
            row["structure"] = "n/a - tabular generator, synthetic nodes have no edges"
        elif name == "graphsmote":
            ss = {"degree": degree_sequence(aug_g, syn_ill).astype(float),
                  "clustering": clustering_sequence(aug_g, syn_ill)}
            row["structure"] = {k: val.compare(real_struct[k], ss[k], mmd_max, w1_max) for k in ss}
            plot_structure(name, real_struct, ss, os.path.join(out, "plots", f"{name}_structure.png"))
        else:  # digress: subgraph-level validation vs held-out REAL laundering subgraphs
            to_pairs = lambda gs: [(sg.n, sg.edge_index()) for sg in gs]  # noqa: E731
            r_sub = graph_stat_samples(to_pairs(gen.holdout_subgraphs))
            f_sub = graph_stat_samples(to_pairs(gen.train_subgraphs))
            g_sub = graph_stat_samples(to_pairs(gen.last_samples))
            row["structure"] = {k: val.compare(r_sub[k], g_sub[k], mmd_max, w1_max)
                                for k in ("degree", "clustering")}
            row["structure_noise_floor"] = {k: val.compare(r_sub[k], f_sub[k]) for k in ("degree", "clustering")}
            row["subgraph_quality"] = gen.quality()
            row["subgraphs"] = {"train": len(gen.train_subgraphs), "holdout": len(gen.holdout_subgraphs),
                                "generated": len(gen.last_samples),
                                "noise_samples_per_graph": gen.model.noise_samples_used}
            plot_structure(name, r_sub, g_sub, os.path.join(out, "plots", f"{name}_structure.png"))
        if not a.no_ablation:
            row["ablation_val_auprc"] = rf_val_auprc(aug_g, aug_s, seed)
            row["ablation_delta"] = row["ablation_val_auprc"] - report["ablation_baseline_val_auprc"]
        if not a.no_save:
            mdir = os.path.join(out, name)
            skeys = keys + [f"synthetic:{name}:{i}" for i in range(syn.num_nodes)]
            dio.save_graph(aug_g, os.path.join(mdir, "graph"), node_keys=skeys, feature_names=names,
                           meta={"dataset": f"augmented:{name}", "base_fingerprint": dio.graph_fingerprint(g),
                                 "generator": name, "seed": seed, "n_synthetic": int(syn.num_nodes)},
                           write_edge_csv=False)
            dio.save_split(aug_s, os.path.join(mdir, "splits"))
            extra = {"parents": None if gen.last_parents is None else gen.last_parents.tolist(),
                     "subgraph_ids": None if gen.last_subgraph_ids is None else gen.last_subgraph_ids.tolist(),
                     "typologies": getattr(gen, "last_typologies", None),
                     "fit_notes": getattr(gen, "fit_notes", [])}
            dio.write_json(extra, os.path.join(mdir, "synthetic_meta.json"))
        report["methods"].append(row)
        f = row["feature"]
        print(f"[{name}] fit {t_fit:.1f}s gen {t_gen:.1f}s | feature MMD {f['mmd']:.3f} W1 {f['w1']:.3f} "
              f"C2ST {f['c2st_auc']:.2f}" + (f" | dAUPRC {row['ablation_delta']:+.4f}" if "ablation_delta" in row else ""))

    if a.amlworld or a.amlsim:
        from bfp.synth.simulators import load_amlsim, load_amlworld

        sims = {}
        if a.amlworld:
            sims["amlworld"] = load_amlworld(a.amlworld)[0]
        if a.amlsim:
            sims["amlsim"] = load_amlsim(a.amlsim)[0]
        report["simulators"] = {}
        for k, sg in sims.items():
            ill = np.flatnonzero(sg.labels == 1)
            report["simulators"][k] = {
                "accounts": sg.num_nodes, "edges": sg.num_edges, "laundering_accounts": int(len(ill)),
                "vs_elliptic_illicit_degree": val.compare(real_struct["degree"], degree_sequence(sg, ill).astype(float))}

    if report["methods"]:
        plot_feature_mmd(report["methods"], floor_feat["mmd"], os.path.join(out, "plots", "feature_mmd.png"))
    report["recommendation"] = recommend(report)
    dio.write_json(report, os.path.join(out, "validation_report.json"))
    with open(os.path.join(out, "validation_report.md"), "w", encoding="utf-8") as f:
        f.write(render_md(report))
    print(f"[synth] report -> {os.path.join(out, 'validation_report.md')}")
    return 0


def recommend(r: dict) -> list[str]:
    rows = {m["method"]: m for m in r["methods"]}
    rec = []
    has_abl = all("ablation_delta" in m for m in rows.values()) and rows

    def best(cands):
        cands = [c for c in cands if c in rows]
        if not cands:
            return None
        key = (lambda c: rows[c]["ablation_delta"]) if has_abl else (lambda c: -rows[c]["feature"]["mmd"])
        return max(cands, key=key)

    t = best(["smote", "ctgan", "tvae", "graphsmote"])
    if t:
        rec.append(f"Member 3 - Random Forest / Isolation Forest: use `{t}` "
                   f"(best {'val-AUPRC gain' if has_abl else 'feature MMD'} among generators that "
                   f"produce feature rows); keep class_weight='balanced' as the control.")
    gnn = best(["graphsmote", "digress"])
    if gnn:
        rec.append(f"Member 3 - GraphSAGE: use `{gnn}` (synthetic nodes are wired into the graph); "
                   "tabular generators add isolated nodes and should not be used for GNNs.")
    if "digress" in rows:
        rec.append("Member 4 - Subgraph-contrastive / temporal GNN: use `digress` - it emits whole "
                   "labelled subgraphs with `subgraph_ids` and typologies (synthetic_meta.json); each "
                   "subgraph lives in one training time step, so temporal ordering is preserved.")
    for m, row in rows.items():
        if has_abl and row["ablation_delta"] < -0.01:
            rec.append(f"`{m}` lowered val AUPRC in the RF ablation ({row['ablation_delta']:+.4f}) - "
                       "treat as harmful unless your model shows otherwise.")
    rec.append("All numbers are a first signal from a fixed RF probe; confirm illicit-class AUPRC "
               "with your own model on the identical split before adopting a method.")
    return rec


def render_md(r: dict) -> str:
    f = lambda x: "-" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.3f}"  # noqa: E731
    ok = lambda b: "pass" if b else "FAIL"  # noqa: E731
    th = r["thresholds"]
    L = ["# Synthetic data - validation report", "",
         f"Seed {r['seed']}. Train before augmentation: {r['train_counts_before']['illicit']:,} illicit / "
         f"{r['train_counts_before']['licit']:,} licit. Each method generates {r['n_synthetic_illicit']:,} "
         f"synthetic illicit nodes (target illicit:licit {r['target_ratio']}). "
         f"{r['holdout_real_illicit']:,} real train-illicit nodes were held out of fitting and are the "
         f"reference set.", "",
         f"Thresholds: MMD <= {th['mmd_max']}, W1 (in real-std units) <= {th['wasserstein_max']}. "
         "C2ST AUC: 0.5 = indistinguishable from real, 1.0 = trivially separable.", "",
         "## Feature space (standardised features, synthetic illicit vs held-out real illicit)", "",
         "| Method | MMD | W1 | C2ST AUC | MMD / floor | MMD <= thr | W1 <= thr | fit s | gen s |",
         "|---|---|---|---|---|---|---|---|---|"]
    nf = r["noise_floor"]["feature"]
    L.append(f"| *real vs real (floor)* | {f(nf['mmd'])} | {f(nf['w1'])} | {f(nf['c2st_auc'])} | 1.00 | | | | |")
    for m in r["methods"]:
        x = m["feature"]
        L.append(f"| {m['method']} | {f(x['mmd'])} | {f(x['w1'])} | {f(x['c2st_auc'])} | "
                 f"{x['mmd'] / max(nf['mmd'], 1e-9):.2f} | "
                 f"{ok(x['mmd_pass'])} | {ok(x['w1_pass'])} | {m['fit_seconds']} | {m['generate_seconds']} |")
    L += ["", "*MMD / floor* compares each method with the distance between two REAL samples of the "
          "same size; ~1 means the synthetic rows are as close to held-out real data as real data "
          "itself. If the floor already exceeds the absolute threshold (small held-out sets), judge "
          "by the ratio - an absolute threshold below the floor cannot be met even by real data."]
    L += ["", "## Structure (degree and clustering-coefficient distributions)", "",
          "| Method | Reference | Degree MMD | Degree W1 | Clust. MMD | Clust. W1 | Pass (MMD/W1) |",
          "|---|---|---|---|---|---|---|"]
    fs = r["noise_floor"]["structure"]
    L.append(f"| *real vs real (floor)* | held-out illicit nodes | {f(fs['degree']['mmd'])} | "
             f"{f(fs['degree']['w1'])} | {f(fs['clustering']['mmd'])} | {f(fs['clustering']['w1'])} | |")
    for m in r["methods"]:
        s = m["structure"]
        if isinstance(s, str):
            L.append(f"| {m['method']} | - | n/a | n/a | n/a | n/a | {s} |")
            continue
        refname = "held-out real subgraphs" if m["method"] == "digress" else "held-out illicit nodes"
        passes = all(s[k]["mmd_pass"] and s[k]["w1_pass"] for k in s)
        L.append(f"| {m['method']} | {refname} | {f(s['degree']['mmd'])} | {f(s['degree']['w1'])} | "
                 f"{f(s['clustering']['mmd'])} | {f(s['clustering']['w1'])} | {ok(passes)} |")
        if "structure_noise_floor" in m:
            q = m["structure_noise_floor"]
            L.append(f"| *digress floor: train vs held-out subgraphs* | | {f(q['degree']['mmd'])} | "
                     f"{f(q['degree']['w1'])} | {f(q['clustering']['mmd'])} | {f(q['clustering']['w1'])} | |")
    for m in r["methods"]:
        if "subgraph_quality" in m:
            q, sg = m["subgraph_quality"], m["subgraphs"]
            L += ["", "## DiGress subgraph quality", "",
                  f"Trained on {sg['train']} real laundering subgraphs ({sg['holdout']} held out), "
                  f"{sg['noise_samples_per_graph']} noise samples per graph; generated {sg['generated']}.", "",
                  "| Validity (connected, >=1 illicit) | Uniqueness | Novelty | Typology match |",
                  "|---|---|---|---|",
                  f"| {f(q['validity'])} | {f(q['uniqueness'])} | {f(q['novelty'])} | {f(q['typology_match'])} |",
                  "", "Generated typologies: " + ", ".join(f"{k} {v}" for k, v in q["typology_counts"].items())]
    if "ablation_baseline_val_auprc" in r:
        L += ["", "## Ablation probe (RandomForest on [x, mean-neighbour x], val illicit AUPRC)", "",
              "| Training set | Val AUPRC | Delta |", "|---|---|---|",
              f"| real only | {f(r['ablation_baseline_val_auprc'])} | |"]
        for m in r["methods"]:
            L.append(f"| + {m['method']} | {f(m['ablation_val_auprc'])} | {m['ablation_delta']:+.4f} |")
    if r.get("simulators"):
        L += ["", "## Simulators", ""]
        for k, v in r["simulators"].items():
            L.append(f"- {k}: {v['accounts']:,} accounts, {v['edges']:,} edges, "
                     f"{v['laundering_accounts']:,} laundering accounts; degree MMD vs Elliptic illicit "
                     f"{f(v['vs_elliptic_illicit_degree']['mmd'])}")
    L += ["", "## Recommendation to Members 3 & 4", ""] + [f"- {x}" for x in r["recommendation"]]
    L += ["", "Augmented sets: `artifacts/synth/<method>/graph` + `splits` (same format as Member 1; "
          "synthetic rows have provenance=1 and appear in train only).", ""]
    return "\n".join(L)


if __name__ == "__main__":
    raise SystemExit(main())
