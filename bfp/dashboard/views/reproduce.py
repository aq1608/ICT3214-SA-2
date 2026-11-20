"""Reproduce page: commands, data provenance, artifact freshness, system diagram."""
from __future__ import annotations

import os

from ..common import ARTIFACTS, REPORTS, WALLETS, _ago, _guide, _load_json, _st, load


# --------------------------------------------------------------------------- #
# reproduce: data provenance, artifact freshness, commands, system diagram
# --------------------------------------------------------------------------- #
#: (step, command, what it writes) in run order
REPRO_STEPS = [
    ("0. Everything below in one go (steps 2-8, inside the project image)",
     "sh scripts/reproduce.sh",
     "all batch results; `sh scripts/reproduce.sh train demo` runs only the named steps"),
    ("1. Fetch the raw data", "python scripts/fetch_data.py",
     "data/raw/ (Elliptic++, OFAC, Ransomwhere, CryptoScamDB) + MANIFEST.json. Files placed "
     "by hand are added with `--record`"),
    ("2. Build the graphs", "python scripts/build_data.py --config configs/default.yaml",
     "artifacts/graph, splits, wallets/, address + feed indexes, data_report.json"),
    ("3. Generate + validate synthetic data", "python scripts/run_synth.py",
     "artifacts/synth/<generator>/ + validation_report.json + plots"),
    ("4. Train + compare detectors", "python scripts/train_detect.py",
     "artifacts/results/, checkpoints/ (winner chosen on validation), results/curves/. "
     "Trains on the data `detect.train_graph` names in configs/default.yaml (SMOTE-augmented) "
     "and refits on train+val before the test. The real-data, train-only baseline: "
     "`python scripts/train_detect.py --graph artifacts/graph --split artifacts/splits "
     "--no-refit --results artifacts/results_real --checkpoints=`"),
    ("5. Detectors on synthetic-augmented data",
     "python scripts/train_detect.py --graph artifacts/synth/graphsmote/graph "
     "--split artifacts/synth/graphsmote/splits --no-refit "
     "--results artifacts/results_aug/graphsmote --checkpoints=",
     "artifacts/results_aug/<generator>/ (repeat for digress, smote ...)"),
    ("6. Wallet detector", "python scripts/train_wallet_detector.py",
     "artifacts/results_wallets/ (with the validation-tuned threshold), scores_wallets.npy"),
    ("7. Attribution coverage",
     "python scripts/run_attribution.py --scores artifacts/scores_wallets.npy",
     "artifacts/reports/attribution/ (coverage, named actors, STIX per actor)"),
    ("8. End-to-end demo", "python scripts/demo.py --seed 42",
     "artifacts/reports/ (forensic reports, STIX), stream/replay.json"),
    ("9. Train the live-chain model on simulator-generated data (demo stopped)",
     "powershell -ExecutionPolicy Bypass -File scripts\\docker.ps1 train-live",
     "artifacts/checkpoints/chain_model.pkl + results_live/chain_model.json; runs a separate "
     "fast regtest chain (seed 7) for about 15 minutes, then removes it"),
    ("10. Everything at once (dashboard + live demo)",
     "powershell -ExecutionPolicy Bypass -File scripts\\docker.ps1 start",
     "runs step 8 in the background, serves this dashboard on http://localhost:8501 and "
     "starts the live regtest chain; attack / status / logs / reset are on Demo control. "
     "Stop with `scripts\\docker.ps1 stop` (WSL/macOS: scripts/docker.sh)"),
]

#: artifacts whose age is shown (label, path)
REPRO_ARTIFACTS = [
    ("Transaction graph report", f"{ARTIFACTS}/data_report.json"),
    ("Wallet graph report", f"{ARTIFACTS}/wallets/data_report.json"),
    ("Synthetic-data report", f"{ARTIFACTS}/synth/validation_report.json"),
    ("Detector results", f"{ARTIFACTS}/results/random_forest.json"),
    ("Selected detector", f"{ARTIFACTS}/checkpoints/winner.json"),
    ("Real-data baseline results", f"{ARTIFACTS}/results_real/random_forest.json"),
    ("Augmented-data results", f"{ARTIFACTS}/results_aug"),
    ("Wallet detector", f"{ARTIFACTS}/results_wallets/wallet_graphsage.json"),
    ("Attribution coverage", f"{REPORTS}/attribution/coverage.json"),
    ("Forensic reports", f"{REPORTS}/reports.json"),
    ("Stream replay", f"{ARTIFACTS}/stream/replay.json"),
    ("Live-chain trained model", f"{ARTIFACTS}/results_live/chain_model.json"),
    ("Live monitor state", f"{ARTIFACTS}/live/state.json"),
]

PIPELINE_DOT = """digraph P {
rankdir=LR; bgcolor="transparent"; nodesep=0.25; ranksep=0.45;
node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=11,
      fillcolor="#e4e7ec", color="#adbac7"];
edge [color="#888888"];
raw [label="Raw data\\nElliptic++ · OFAC\\nRansomwhere · CryptoScamDB", fillcolor="#d0e1f9"];
build [label="Data engineering\\n(build_data)"];
synth [label="Synthetic data\\nSMOTE · GraphSMOTE\\nCTGAN · TVAE · DiGress"];
detect [label="Detection\\nRF · IF · GraphSAGE\\nTemporal GNN · Contrastive"];
attr [label="Attribution\\nfeed match · clustering\\nATT&CK · STIX 2.1"];
expl [label="Explanation\\nSubgraphX · fund flow\\nforensic report"];
stream [label="Streaming scorer\\n(sliding window)"];
live [label="Live regtest chain\\nsimulator + monitor\\n(rules + trained model)", fillcolor="#fde2c8"];
train [label="Train live model\\non simulator-generated\\nlabelled snapshots", fillcolor="#fde2c8"];
dash [label="Dashboard", fillcolor="#d3f0d8"];
raw -> build -> detect -> attr -> expl -> dash;
build -> synth -> detect;
detect -> stream -> dash;
live -> dash;
live -> train -> live;
}"""


def manifest_rows(manifest: dict) -> list[dict]:
    """MANIFEST.json -> table rows (source, file, size MB, fetched, sha256 prefix)."""
    rows = []
    for k, v in sorted((manifest or {}).items()):
        parts = k.replace("\\", "/").split("/")
        rows.append({"source": parts[0] if len(parts) > 1 else "-", "file": parts[-1],
                     "size (MB)": round((v.get("bytes") or 0) / 1e6, 1),
                     "fetched (UTC)": str(v.get("fetched_utc", ""))[:16].replace("T", " "),
                     "sha256": str(v.get("sha256", ""))[:12] + "…"})
    return rows


def reproduce() -> None:
    """How to reproduce every number on this dashboard."""
    st = _st()
    st.header("Reproduce")
    from datetime import datetime, timezone

    import pandas as pd

    _guide(st, """
Every page reads files that a script wrote; nothing is trained or scored live. This page lists
the scripts in run order, where the raw data came from (with checksums), how old each result
file is, and how the parts fit together. Re-running the scripts with the same seed (42)
reproduces the same files.
""", "Everything on this dashboard can be rebuilt from the raw data with the commands below, "
       "in order. Data sources are pinned by SHA-256 checksum, and the seed is fixed at 42.")

    st.subheader("System overview")
    st.graphviz_chart(PIPELINE_DOT, use_container_width=True)

    st.subheader("Commands, in order")
    for step, cmd, writes in REPRO_STEPS:
        st.markdown(f"**{step}** → {writes}")
        st.code(cmd, language="bash")

    st.subheader("Data sources")
    man = _load_json("data/raw/MANIFEST.json")
    if man:
        st.dataframe(pd.DataFrame(manifest_rows(man)), hide_index=True,
                     use_container_width=True)
        st.caption("From `data/raw/MANIFEST.json`, written by `scripts/fetch_data.py`: every "
                   "raw file the build reads, and nothing else. The raw files are not in the "
                   "repository; the checksums pin exactly which versions were used. Both graphs "
                   "are built from the Elliptic++ files, which contain the original Elliptic "
                   "transactions plus 17 de-anonymised features, so no Kaggle login is needed. "
                   "The feeds change daily: re-fetching them changes their checksums and can "
                   "shift the feed counts slightly.")
    else:
        st.caption("`data/raw/MANIFEST.json` not found: run `scripts/fetch_data.py`.")
    for label, path in (("Transaction graph", f"{ARTIFACTS}/data_report.json"),
                        ("Wallet graph", f"{WALLETS}/data_report.json")):
        dr = load(path)
        if dr:
            g = dr.get("graph") or {}
            cl = g.get("cleaning") or {}
            done = [f"{k.replace('_', ' ')} {v:,}" for k, v in cl.items()
                    if isinstance(v, int) and v and k != "edges_raw"]
            st.markdown(f"**{label}** · fingerprint `{str(dr.get('fingerprint', '?'))[:16]}` · "
                        f"{g.get('num_nodes', 0):,} nodes · {g.get('num_edges', 0):,} edges · "
                        f"{g.get('num_features', '?')} features"
                        + (f" · cleaning: {', '.join(done)}" if done else ""))

    st.subheader("How fresh is each result?")
    now = datetime.now(timezone.utc)
    rows = []
    for label, path in REPRO_ARTIFACTS:
        if os.path.exists(path):
            t = datetime.fromtimestamp(os.path.getmtime(path), timezone.utc)
            rows.append({"result": label, "file": path,
                         "written (UTC)": t.strftime("%Y-%m-%d %H:%M"),
                         "age": _ago((now - t).total_seconds())})
        else:
            rows.append({"result": label, "file": path, "written (UTC)": "missing", "age": "-"})
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    st.caption("If a downstream result (e.g. forensic reports) is older than what it depends on "
               "(e.g. detector results), re-run its step above.")
