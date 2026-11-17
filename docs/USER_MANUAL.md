# User manual: Blockchain Forensics Pipeline (`bfp`)

This manual is for anyone who wants to **run** the pipeline and **use** its
dashboard: markers, investigators and teammates. It doesn't explain how the
models work. That is in the report and in the per-member docs listed at the
end.

The pipeline follows Bitcoin transactions through three stages, **Detect →
Attribute → Explain**:

1. **Detect.** A trained detector gives each transaction a probability that it
   is illicit.
2. **Attribute.** Flagged addresses are checked against threat-intelligence
   feeds (OFAC, Ransomwhere, CryptoScamDB) and grouped into actors. They are
   mapped to MITRE ATT&CK techniques and exported as STIX 2.1.
3. **Explain.** Each alert gets an explanation subgraph, its fund-flow paths
   and a written forensic report.

All results are computed ahead of time and saved under `artifacts/`. The
dashboard only reads those files. It never trains or scores anything itself, so
it starts quickly and stays stable during a presentation.

---

## 1. Choose how to run it

| Route | Use it when | What you need |
|---|---|---|
| **A. Docker (recommended)** | You want everything, including the live-chain demo, with one command | Docker Desktop (Windows/macOS) or Docker Engine (Linux), about 4 GB free disk |
| **B. Python venv** | You don't have Docker, or you want to run single scripts or the tests | Python **3.11 or 3.12** (not 3.13+, because `torch-sparse` won't build) |

Both routes need the **data artifacts** (section 2) first.

---

## 2. Get the data artifacts

The large data files are **not** stored in git. You need one of these:

- **The team data drop (fastest).** Unzip the Members 1 and 2 archive into
  `artifacts/` so that `artifacts/graph/`, `artifacts/splits/`, `artifacts/synth/`
  and `artifacts/wallets/` exist. Check that the fingerprint at the top of
  `artifacts/data_report.md` is `d07a1eec7eb8ae93`. `scripts/demo.py` refuses to
  run if it doesn't match.
- **Rebuild from the raw data.** This needs Kaggle credentials for Elliptic.
  See [`DATA.md`](DATA.md) for the manual download steps (Elliptic2 needs a
  request form). The commands are:

```bash
python scripts/fetch_data.py          # datasets + CTI feeds into data/raw/
python scripts/build_data.py          # -> artifacts/graph, splits, address_index
python scripts/run_synth.py           # -> artifacts/synth (Member 2)
```

Trained checkpoints (`artifacts/checkpoints/`) and the model comparison results
(`artifacts/results/`) are already committed.

---

## 3. Route A: Docker

From the repository root:

```powershell
# Windows PowerShell
powershell -ExecutionPolicy Bypass -File scripts\docker.ps1 start
```
```bash
# WSL / macOS / Linux
scripts/docker.sh start
```

This will:

1. build the image (the first build takes a few minutes),
2. run the **batch demo** once in the background (about 5 minutes; it writes
   `artifacts/reports/`),
3. start the **dashboard** on <http://localhost:8501>,
4. start the **live chain**: a private Bitcoin regtest node, the traffic
   simulator and the block monitor.

The script opens **http://localhost:8501/demo-control**. That page shows the
status and logs of every container, plus the batch demo's progress.

To stop everything:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\docker.ps1 stop
```

`stop` removes the containers but keeps the chain data. To start a fresh chain,
use **Reset live chain** on the Demo control page.

A plain `docker compose up --build` also works. It runs the batch demo and the
dashboard, without the live chain.

> The dashboard only listens on `127.0.0.1`. It isn't reachable from other
> machines, which is deliberate, because the Demo control page has a reset button.

---

## 4. Route B: Python virtual environment

```powershell
py -3.12 -m venv .venv
.venv\Scripts\activate                     # macOS/Linux: source .venv/bin/activate
pip install -e .[dev,ui,attribution]
pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cpu
pip install torch-geometric==2.8.1
```

The tested, pinned versions are in `requirements.lock`. To match them exactly,
run `pip install -r requirements.lock`.

### 4.1 Run the whole pipeline once

```bash
python scripts/demo.py --seed 42
```

| Option | Default | Meaning |
|---|---|---|
| `--detector` | `random_forest` | Which detector to use. The benchmark winner is in `artifacts/checkpoints/winner.json` |
| `--seed` | `42` | Random seed. The same seed gives byte-identical outputs |
| `--max-reports` | `25` | How many flagged transactions get a full forensic report |
| `--no-attribution` | off | Skip the feed matching / STIX stage |
| `--artifacts` / `--out` | `artifacts` | Input folder and output folder |

Output goes to `artifacts/reports/` (forensic reports, STIX bundle, run
summary) and `artifacts/stream/replay.json` (the streaming replay). The script
exits with a non-zero code and a clear message if any stage fails.

### 4.2 Open the dashboard

```bash
python -m bfp.dashboard.serve
# or: streamlit run bfp/dashboard/app.py
```

Then open <http://localhost:8501>.

### 4.3 Other useful commands

| Task | Command |
|---|---|
| Retrain and benchmark all detectors | `python scripts/train_detect.py` |
| Only the fast baselines | `python scripts/train_detect.py --models random_forest isolation_forest` |
| Train on an augmented set | `python scripts/train_detect.py --graph artifacts/synth/graphsmote/graph --split artifacts/synth/graphsmote/splits` |
| Wallet-level detector (for attribution) | `python scripts/train_wallet_detector.py` |
| Attribution on wallet scores | `python scripts/run_attribution.py --scores artifacts/scores_wallets.npy --reports 10` |
| Run the test suite | `pytest` |

---

## 5. Using the dashboard

The sidebar groups the pages into four sections. A page marked **(no data)**
is waiting for an artifact that hasn't been produced yet. Run
`scripts/demo.py`, or wait for the Docker batch demo to finish. Every page
opens with an **In plain words** summary and a collapsible **How to read this
page** box. The sidebar also has a glossary of terms (AUPRC, STIX, peel chain
and so on).

### Detect

| Page | What it shows | What to do with it |
|---|---|---|
| **Overview** | Dataset size, label balance, the winning detector and its headline scores | Start here for the overall picture |
| **Model comparison** | All five detectors on the same temporal split: AUPRC (the main metric), precision/recall/F1 at the 95th to 99th percentile thresholds, PR curves, and a comparison with Weber et al. (2019) | Shows why the winner was picked. The winner is chosen on **validation** AUPRC. Test results are only reported |
| **Live stream** | The test period (time steps 35 to 49) replayed as a stream through the sliding-window scorer: alerts per window, batch latency against the 2000 ms budget, and whether degraded mode was triggered | Shows that detection can run in near real time |

### Attribute & explain

| Page | What it shows | What to do with it |
|---|---|---|
| **Entity investigation** | A table of flagged transactions. Filter by All, Attributed or Unattributed. For each one: risk score, actor, ATT&CK techniques, wallets, the top contributing features and the narrative report | Pick one alert and read its full case |
| **Fund-flow / explanation** | For the selected entity: the explanation subgraph (SubgraphX, or GNNExplainer as the fallback) with its fidelity and sparsity, plus the fund-flow paths up to 5 hops | Shows *why* it was flagged and *where the money went* |
| **Wallets** | The Elliptic++ wallet graph, wallet-level detector scores, and how many flagged wallets match a feed | This is where real addresses show up. Elliptic transaction ids are anonymised |
| **Downloads** | The forensic reports, STIX 2.1 bundle(s) and run summary as files | Hand these to an analyst or import them into a TIP |

### Data

| Page | What it shows |
|---|---|
| **Synthetic-data validation** | For each augmentation method (SMOTE, GraphSMOTE, CTGAN, TVAE, DiGress): MMD and Wasserstein-1 against the acceptance thresholds, and the effect of each augmented training set on detection |
| **Reproduce** | Scripts in run order, where the raw data came from (with SHA-256 checksums), how old each result file is, and how the parts fit together |

### Live demo (Docker route only)

| Page | What it shows |
|---|---|
| **Live chain** | New regtest blocks scored as they are mined, live alerts with their attribution and ATT&CK mapping, the fund-flow graph and a timeline. It refreshes every 3 seconds |
| **Demo control** | **Start attack** (begins a simulated ransomware laundering campaign: peel chain → fan-out → sweep → exchange cash-out), **Reset live chain**, and the status and logs of each container |

A typical live demo goes like this. Open **Live chain** in one tab and **Demo
control** in another. Press **Start attack**. Within a few blocks (about 5
seconds each) the ransom address, then the peel-chain hops, then the mules
appear as alerts. Each one is attributed to `DemoLocker (simulated)`. The full
script and a pre-recorded fallback are in [`LIVE_DEMO.md`](LIVE_DEMO.md).

> Everything on the live chain is simulated. Regtest coins have no value, and the
> CTI entry is fake and labelled that way everywhere.

---

## 6. Configuration

All settings are in `configs/default.yaml`. The ones you're most likely to
change:

| Key | Default | Effect |
|---|---|---|
| `seed` | `42` | Global random seed |
| `split.t_train_end` / `split.t_val_end` | `29` / `34` | Temporal split: train 1 to 29, validation 30 to 34, test 35 to 49 (the same test set as Weber et al.) |
| `stream.window_unit` | `time_steps` | `time_steps` for replaying Elliptic, `seconds` for a source with real timestamps |
| `stream.window_steps` | `3` | Window length when the unit is `time_steps` |
| `stream.window_size_seconds` | `3600` | Window length when the unit is `seconds` |
| `stream.latency_budget_ms` | `2000` | Per-batch budget. Going over it puts the scorer into degraded mode (a wider batching interval) until a batch fits again |
| `stream.operating_threshold` | `0.5` | Scores at or above this value become alerts and go to attribution |
| `address.strict_address_format` | `false` | Set to `true` only for datasets with real addresses |
| `synth.mmd_max` / `synth.wasserstein_max` | `0.1` | Acceptance thresholds for synthetic data |

---

## 7. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `demo.py` stops with "unexpected data fingerprint" | Your `artifacts/` comes from a different build. Get the team data drop again, or rebuild (section 2) |
| Every page shows **(no data)** | `artifacts/` is empty or in the wrong place. Run the commands from the repository root |
| `pip` fails on `torch-sparse` / `torch-scatter` | Your Python is 3.13 or newer. Use 3.11 or 3.12. Those packages aren't needed for the default setup |
| `python` has no `pip` (for example the MSYS2 or Windows Store stub) | Use the official CPython installer, then `py -3.12 -m venv .venv` |
| Dashboard shows "Page not found" on a deep link | Start it with `python -m bfp.dashboard.serve`, which includes the fix, rather than plain `streamlit run` |
| Live chain shows no blocks | Check that the `bitcoind`, `simulator` and `monitor` containers are running on **Demo control**, and read their logs there |
| Port 8501 already in use | Stop the other Streamlit / dashboard instance, or add `--server.port=8502` |
| Docker on Windows: scripts fail with `\r` errors | The repo already handles this. If it still happens, run `git config core.autocrlf input` and clone again |

---

## 8. Further reading

| Topic | Document |
|---|---|
| Datasets, data dictionary, split | [`DATA.md`](DATA.md) |
| Synthetic data and validation | [`SYNTH.md`](SYNTH.md) |
| Detectors and comparison | [`MEMBER4_HANDOFF.md`](MEMBER4_HANDOFF.md), `artifacts/results/comparison.md` |
| Attribution, STIX, explainability | [`ATTRIBUTION.md`](ATTRIBUTION.md) |
| Live chain design and presentation script | [`LIVE_DEMO.md`](LIVE_DEMO.md) |
| Package layout and ownership | [`../README.md`](../README.md) |
