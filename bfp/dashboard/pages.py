"""Dashboard page render functions (Member 6).

Every page reads PRECOMPUTED artifacts only (never trains or scores live):
`artifacts/results/*.json` (detector metrics), `artifacts/data_report.json`
(dataset stats), `artifacts/synth/validation_report.json` (synthetic quality),
and - once Member 5 produces them - STIX bundles and forensic reports under
`artifacts/reports/`. Pages whose inputs are absent render an explicit
"stage unavailable" message (Requirement 12.2) instead of failing.

These functions are import-side-effect free: Streamlit calls happen only when a
page function runs, so the module imports cleanly without a running server.
"""
from __future__ import annotations

import glob
import json
import os

ARTIFACTS = "artifacts"


# --------------------------------------------------------------------------- #
# small artifact loaders (pure; no Streamlit)
# --------------------------------------------------------------------------- #
def _load_json(path: str):
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def load_results(results_dir: str = f"{ARTIFACTS}/results") -> dict[str, dict]:
    out = {}
    for p in sorted(glob.glob(os.path.join(results_dir, "*.json"))):
        out[os.path.splitext(os.path.basename(p))[0]] = _load_json(p)
    return out


def load_data_report() -> dict | None:
    return _load_json(f"{ARTIFACTS}/data_report.json")


def load_synth_report() -> dict | None:
    return _load_json(f"{ARTIFACTS}/synth/validation_report.json")


def _st():
    import streamlit as st
    return st


# --------------------------------------------------------------------------- #
# pages
# --------------------------------------------------------------------------- #
def overview() -> None:
    """KPIs: dataset label counts + best model AUPRC (Requirement 12.1)."""
    st = _st()
    st.header("Overview")
    dr = load_data_report()
    results = load_results()
    if dr is None and not results:
        st.info("No artifacts found yet. Run `scripts/build_data.py` and "
                "`scripts/train_detect.py` first.")
        return
    cols = st.columns(3)
    if dr:
        lc = dr.get("label_counts", {})
        cols[0].metric("Illicit nodes", lc.get("illicit", "-"))
        cols[1].metric("Licit nodes", lc.get("licit", "-"))
        cols[2].metric("Unknown nodes", lc.get("unknown", "-"))
    if results:
        best = max(results.values(), key=lambda r: r.get("auprc", 0.0))
        st.metric("Best detector AUPRC",
                  f"{best.get('auprc', 0):.4f}", help=f"model: {best.get('model_id','?')}")


def model_comparison() -> None:
    """Measured vs published AUPRC / F1 across detectors (Requirement 5.3)."""
    st = _st()
    st.header("Model comparison")
    results = load_results()
    if not results:
        st.warning("Stage unavailable: no detector results in `artifacts/results/`. "
                   "Run `scripts/train_detect.py`.")
        return
    rows = []
    for mid, r in results.items():
        best_f1 = max((r.get("f1") or {}).values(), default=0.0)
        pub = (r.get("published") or {}).get("random_forest_f1")
        rows.append({"model": mid, "AUPRC": round(r.get("auprc", 0.0), 4),
                     "best illicit F1": round(best_f1, 4),
                     "published RF F1 (Weber)": pub})
    rows.sort(key=lambda d: d["AUPRC"], reverse=True)
    st.dataframe(rows, use_container_width=True)
    st.caption("AUPRC is the primary metric; F1 is the like-for-like comparison "
               "to Weber et al. 2019 (illicit class, test steps 35-49).")


def live_stream() -> None:
    """Streaming replay readouts (Requirements 11.6, 11.7)."""
    st = _st()
    st.header("Live-stream replay")
    data = _load_json(f"{ARTIFACTS}/stream/replay.json")
    if data is None:
        st.warning("Stage unavailable: no streaming replay at "
                   "`artifacts/stream/replay.json` yet.")
        return
    st.metric("Mean batch latency (ms)", round(data.get("mean_latency_ms", 0), 2))
    st.metric("Throughput (events/s)", round(data.get("throughput", 0), 1))
    st.line_chart(data.get("alerts_per_step", []))


def entity_investigation() -> None:
    """Score -> attribution -> ATT&CK -> STIX -> report for a selected entity
    (Requirements 12.1, 12.2). Missing stages are flagged, upstream still shown."""
    st = _st()
    st.header("Entity investigation")
    results = load_results()
    if not results:
        st.warning("Stage unavailable: no detections yet. Run `scripts/train_detect.py`.")
        return
    st.success("Detection stage: available")
    # attribution / STIX / report come from Member 5 (artifacts/reports/)
    for stage, path in (("Attribution", f"{ARTIFACTS}/reports/attribution.json"),
                        ("STIX bundle", f"{ARTIFACTS}/reports/stix.json"),
                        ("Forensic report", f"{ARTIFACTS}/reports/report.md")):
        if os.path.exists(path):
            st.success(f"{stage} stage: available")
        else:
            st.info(f"{stage} stage: unavailable (awaiting Member 5 output)")


def fund_flow_view() -> None:
    """Interactive fund-flow / explanation subgraph (Requirements 9.3, 9.5)."""
    st = _st()
    st.header("Fund-flow / explanation")
    path = f"{ARTIFACTS}/reports/explanation.json"
    if not os.path.exists(path):
        st.info("Stage unavailable: no explanation artifacts yet "
                "(awaiting Member 5's SubgraphX / fund-flow output).")
        return
    expl = _load_json(path)
    st.json(expl)


def synthetic_validation() -> None:
    """Real-vs-synthetic distribution quality (Requirements 3.5, 3.6)."""
    st = _st()
    st.header("Synthetic-data validation")
    rep = load_synth_report()
    if rep is None:
        st.warning("Stage unavailable: no `artifacts/synth/validation_report.json`.")
        return
    st.json(rep)
    plot_dir = f"{ARTIFACTS}/synth/plots"
    if os.path.isdir(plot_dir):
        for img in sorted(glob.glob(os.path.join(plot_dir, "*.png"))):
            st.image(img, caption=os.path.basename(img))


def downloads() -> None:
    """Per-entity STIX bundle + forensic report downloads (Requirements 8.1, 9.5)."""
    st = _st()
    st.header("Downloads")
    any_file = False
    for label, path in (("STIX bundle (.json)", f"{ARTIFACTS}/reports/stix.json"),
                        ("Forensic report (.md)", f"{ARTIFACTS}/reports/report.md")):
        if os.path.exists(path):
            any_file = True
            with open(path, "rb") as fh:
                st.download_button(label, fh.read(), file_name=os.path.basename(path))
    if not any_file:
        st.info("Stage unavailable: no STIX bundles or reports to download yet "
                "(awaiting Member 5 output).")