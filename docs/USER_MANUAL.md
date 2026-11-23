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

- **The team data drop (fastest).** Unzip the archive into
  `artifacts/` so that `artifacts/graph/`, `artifacts/splits/`, `artifacts/synth/`
  and `artifacts/wallets/` exist. Check that the fingerprint at the top of
  `artifacts/data_report.md` is `d07a1eec7eb8ae93`. `scripts/demo.py` refuses to
  run if it doesn't match.
  Download Link: https://drive.google.com/file/d/1lxfJ-KsYQwUG4vDy_tuwYinJWxm3c0bm/view?usp=sharing
  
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
| **Demo control** | **Start attack** (begins a simulated ransomware laundering campaign: peel chain → fan-out → sweep → exchange cash-out), **Stop attack** (ends it and turns off the automatic campaigns), **Pause / Resume updates**, **Reset live chain**, and the status and logs of each container |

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
# User manual - Blockchain Forensics Pipeline

ICT3214 Security Analytics, Coursework 2, Team 13.

This manual takes you from a fresh checkout to the running dashboard and live
demo, explains every page, and shows how to reproduce every number. All
commands are run from the repository root, `ICT3214-SA-2/`.

| I want to... | Go to |
|---|---|
| See the results with the least effort | [2. Quick start](#2-quick-start-about-10-minutes) |
| Understand a page of the dashboard | [3. The dashboard, page by page](#3-the-dashboard-page-by-page) |
| Run the real-time demo | [4. The live demo](#4-the-live-demo) |
| Rebuild the numbers from the raw data | [5. Reproduce the results](#5-reproduce-the-results) |
| Change a setting (split, training data, streaming window) | [7. Configuration](#7-configuration) |
| Fix something that does not work | [8. Troubleshooting](#8-troubleshooting) |

---

## 1. What you need

| Requirement | Notes |
|---|---|
| Docker Desktop (Windows / macOS) or Docker Engine (Linux) | The only hard requirement. 8 GB of memory for Docker is enough to run the demo; 12 GB or more to rebuild the data |
| About 12 GB of free disk | 6 GB image, 2 GB raw data, 2 GB artifacts |
| Internet for the first build | The image downloads PyTorch and the Bitcoin Core image once; afterwards everything runs offline |
| A browser | The dashboard is served on `http://localhost:8501` |

No Python installation is needed on the host: everything runs inside the
project image. Python 3.11 with a virtual environment also works (section 6).

**What is in the submission**

| Folder | Contents |
|---|---|
| `bfp/` | The pipeline package: `data`, `synth`, `detect`, `eval`, `attribute`, `explain`, `stream`, `chain` (live demo), `dashboard` |
| `scripts/` | Command-line entry points (fetch, build, train, demo, start/stop) |
| `configs/default.yaml` | Every setting: dataset, split, thresholds, generators |
| `artifacts/` | Precomputed results the dashboard reads. Not in Git; supplied in the submission zip |
| `data/raw/MANIFEST.json` | Source URL and SHA-256 of every raw file. The raw files themselves are downloaded (section 5) |
| `tests/` | The test suite |
| `docs/` | This manual, the data dictionary and the design notes |

---

## 2. Quick start (about 10 minutes)

**Windows (PowerShell)**

```bash
powershell -ExecutionPolicy Bypass -File scripts\docker.ps1 start
```

**macOS / Linux / WSL**

```bash
scripts/docker.sh start
```

The script builds the image (the first run takes several minutes), starts
everything and opens **http://localhost:8501/demo-control** in the browser.

What starts:

| Component | What it does |
|---|---|
| Dashboard | The web app on port 8501 |
| Batch demo | Runs the Detect, Attribute, Explain pipeline once on the Elliptic++ data (about 5 minutes) and refreshes the forensic reports |
| Bitcoin node, simulator, monitor | The live demo: a private Bitcoin test network, scored block by block |
| Block explorer | Optional, on `http://localhost:3002`; skip it with `-NoExplorer` (`--no-explorer`) |
| Ops agent | Reports container status and logs to the dashboard, and performs the Reset action |

The dashboard works at once with the precomputed artifacts; you do not have to
wait for the batch demo.

To stop everything:

```bash
powershell -ExecutionPolicy Bypass -File scripts\docker.ps1 stop
```

Stopping removes the containers but keeps the Bitcoin test chain, so the next
start continues where it left off.

---

## 3. The dashboard, page by page

The sidebar follows the pipeline. Every page starts with a blue box that states
the result in plain words, and a **How to read this page** panel that explains
each number and chart. The **Glossary** at the bottom of the sidebar defines
every term.

A page marked *(no data)* is waiting for a result file; the page itself says
which script writes it.

### Start here

**Overview.** Four boxes, left to right: *Detect* (quality of the selected
detector on unseen data), *Attribute* (named actors found), *Explain* (forensic
reports written) and *Live* (precision and recall of the real-time demo). Each
box links to its detail page. Below: the dataset's label counts, and a chart of
transactions per time step with the train / validation / test periods shaded
and the dark-market shutdown marked.

### 1 · Detect

**Model comparison.** The five detectors side by side: Random Forest, Isolation
Forest, GraphSAGE, Temporal GNN and Subgraph-contrastive GNN. The selected
detector (★) is the one with the best *validation* score; test scores are
reported only. Dashed lines are the figures published by Weber et al. (2019).
Below: precision and recall against the threshold, precision-recall curves, and
a confusion matrix for any model.

**Stream replay.** The test period replayed as if it were arriving live, one
time step at a time through a sliding window. Shows alerts per step, scoring
latency against the 2,000 ms budget, and detection quality per step, including
the collapse after the dark-market shutdown at step 43. This is a replay of
recorded data; the genuinely live demo is the Live chain page.

**Synthetic data.** Five generators of synthetic illicit examples (SMOTE,
GraphSMOTE, CTGAN, TVAE, DiGress): how realistic their output is, and whether
adding it to the training data helps the real detectors.

### 2 · Attribute & explain

**Entity investigation.** Pick one reported transaction and follow it through
the pipeline. Two kinds of transaction are listed:

- *Top alerts*: the detector's most suspicious transactions in the test period.
- *CTI-linked*: transactions that send from or pay to an address on a threat
  feed. They are listed whatever their score, so attribution can be seen on real
  data. One that scores below the threshold is reported as LICIT.

Three tabs for the selected transaction: **Summary** (score, the features that
drove it, attribution, ATT&CK techniques, money trail), **Explanation graph**
(the smallest group of neighbouring transactions that reproduces the score) and
**Report & downloads** (the written report, and STIX 2.1 files for import into
tools such as OpenCTI or MISP).

**Wallets & actors.** The same analysis at wallet level, where threat feeds can
actually match: the wallet detector with its validation-tuned threshold, the
score distribution, and the named actors with what the feeds say about them
(sanction programme, ransom payments received, active dates).

**Threat feeds.** What the three feeds contain (OFAC sanctions, Ransomwhere,
CryptoScamDB), how many of their addresses exist in the dataset at all, and
what the dataset's own labels say about those. This page explains why most
alerts cannot be attributed.

### 3 · Live demo

**Live chain.** The real-time demo; see section 4.

### Admin

**Demo control.** Start an attack, see the state and logs of every component,
and reset the live chain.

**Reproduce.** The commands that rebuild every result, the source and checksum
of every raw file, how old each result file is, and a system diagram.

---

## 4. The live demo

### What it is

A real Bitcoin Core node runs on your computer on a private test network
(*regtest*): real Bitcoin software, worthless coins, no connection to the
internet. A **simulator** makes ordinary payments every five seconds and, on
request, runs a ransomware laundering campaign: ransom payment, peel chain,
fan-out to mule addresses, sweep, cash-out at an exchange. A **monitor** reads
every new block and scores every address with two detectors:

| Detector | How it works | Uses the threat feed? |
|---|---|---|
| Rules | Hand-written laundering patterns, plus how close an address is to one listed on the (simulated) threat feed | Yes |
| Trained model | A Random Forest trained on labelled data that an earlier simulation generated | No: behaviour only |

An address becomes an alert when either detector crosses its threshold.

### Run an attack

1. Start everything (section 2) and open **Live chain**.
2. Wait until the block height is above 115 and rising. Ordinary traffic,
   including an exchange paying many users at once, should raise no alerts.
3. Press **Start attack** (top right). A red banner names each stage as it
   happens, one stage per block.
4. In the **Alerts** tab, new rows appear each block. *Detected by* says which
   detector flagged each address.
5. Choose an alert in **Alert to investigate**, then open **Investigate**: the
   orange chart shows which rules fired, the purple chart what drove the trained
   model's score.
6. **Fund-flow graph** draws the money trail from the ransom address.
7. **Detection quality** compares the two detectors and shows which laundering
   stage each one catches.
8. **Data** offers the whole run as a labelled dataset.

Press **Pause updates** before scrolling, so the page does not jump (**Resume updates** to follow new blocks again).

### Reset between rehearsals

On **Demo control**, open **Reset live chain**, tick the confirmation and press
**Delete chain and reset**. This removes the Bitcoin test chain and everything
the live demo produced. The dashboard, the batch results and the trained model
stay. Run the start script again for a fresh chain (about 30 seconds).

### Train the live-chain model

The trained model ships in `artifacts/checkpoints/chain_model.pkl`. To train it
again from newly generated data, stop the demo and run:

```bash
powershell -ExecutionPolicy Bypass -File scripts\docker.ps1 train-live
```

(`scripts/docker.sh train-live` on macOS / Linux / WSL.) It takes about fifteen
minutes and does this:

1. Starts a **separate** fast test chain (its own Docker project, one block per
   second, simulator seed 7, a campaign every 40 blocks like the demo). Your demo
   chain is not touched.
2. Lets the simulator run 20 laundering campaigns while the monitor exports one
   labelled row per address per block: the features exactly as they were when
   that address was scored.
3. Trains the model on the earliest 60% of campaigns, tunes its threshold on the
   next 20%, and reports precision and recall on the last 20%.
4. Refits on all rows, saves the model, and removes the training chain.

The next `start` uses the new model. The training report is
`artifacts/results_live/chain_model.json`; the training data is kept beside it.
The demo chain uses a different seed (42), so the model always scores traffic
it was not trained on.

### See the trained model matter

By default the simulated threat feed lists the ransom address at once, so the
rules catch everything. Real feeds are slower. To withhold each feed entry for
12 blocks, which is longer than a campaign lasts:

```bash
$env:BFP_FEED_DELAY = "12"; powershell -ExecutionPolicy Bypass -File scripts\docker.ps1 start
```

(`BFP_FEED_DELAY=12 scripts/docker.sh start` elsewhere.) During a campaign the
rules now have no listed address to trace from, and the *Detection quality* tab
shows how much the trained model catches from behaviour alone.

### Settings

Set these before the start script; all are optional.

| Variable | Default | Meaning |
|---|---|---|
| `BFP_BLOCK_INTERVAL` | 5 | Seconds per block |
| `BFP_ATTACK_AT` | 8 | Round of the first automatic campaign (0 = only on demand) |
| `BFP_ATTACK_EVERY` | 40 | A campaign every N blocks (0 = never) |
| `BFP_SEED` | 42 | Randomness of traffic and campaigns |
| `BFP_FEED_DELAY` | 0 | Blocks before a feed entry reaches the monitor |
| `BFP_CHAIN_MODEL` | `artifacts/checkpoints/chain_model.pkl` | Trained model; set to an empty string for rules only |

---

## 5. Reproduce the results

Every number on the dashboard comes from a file in `artifacts/`, and every file
is written by one script. Seeds are fixed (42), so the same inputs give the same
outputs. The **Reproduce** page lists the same steps and shows how old each
result is.

### 5.1 Get the raw data

```bash
docker compose build demo
```

```bash
docker run --rm -v "${PWD}/data:/app/data" ict3214-sa-2:latest sh -c "pip install -q gdown && python scripts/fetch_data.py"
```

This downloads the Elliptic++ dataset from its public Google Drive folder
(about 1.6 GB) and the three threat feeds (about 37 MB) into `data/raw/`, and
records the source and SHA-256 of each file in `data/raw/MANIFEST.json`.

Check the files against the manifest at any time:

```bash
docker run --rm -v "${PWD}/data:/app/data" ict3214-sa-2:latest python scripts/fetch_data.py --verify
```

Notes:

- The feeds are updated by their publishers. Fetching them again changes their
  checksums and can shift the feed counts slightly. The Elliptic++ files do not
  change.
- Both graphs are built from the Elliptic++ files. They contain the same
  203,769 transactions, links, labels and time steps as the original Elliptic
  dataset, plus 17 further features, so no Kaggle account is needed.
- If Google Drive refuses the download (it limits busy folders), download the
  folder linked from `github.com/git-disl/EllipticPlusPlus` by hand into
  `data/raw/ellipticpp/` and run `python scripts/fetch_data.py --record` to add
  the files to the manifest.

### 5.2 Rebuild everything

The project image has everything every step needs, including the synthetic-data
libraries (SDV for CTGAN / TVAE, matplotlib). `scripts\docker.ps1 start` builds it;
to build it on its own:

```bash
docker compose build demo
```

Then run all seven steps (one to two hours on a laptop CPU):

```bash
docker run --rm -v "${PWD}/data:/app/data" -v "${PWD}/artifacts:/app/artifacts" ict3214-sa-2:latest sh scripts/reproduce.sh
```

To run only some steps, name them:

```bash
docker run --rm -v "${PWD}/data:/app/data" -v "${PWD}/artifacts:/app/artifacts" ict3214-sa-2:latest sh scripts/reproduce.sh train demo
```

| Step | Script | Writes | Shown on |
|---|---|---|---|
| `data` | `build_data.py` (twice: transactions, wallets) | `artifacts/graph`, `splits`, `wallets/`, `feed_addresses.parquet`, `data_report.*` | Overview, Threat feeds |
| `synth` | `run_synth.py` | `artifacts/synth/` | Synthetic data |
| `train` | `train_detect.py` | `artifacts/results/`, `checkpoints/` | Model comparison |
| `augment` | `train_detect.py` on each augmented graph | `artifacts/results_aug/` | Synthetic data |
| `wallets` | `train_wallet_detector.py` | `artifacts/results_wallets/`, `scores_wallets.npy` | Wallets & actors |
| `attribution` | `run_attribution.py` | `artifacts/reports/attribution/` | Wallets & actors, Threat feeds |
| `demo` | `demo.py --seed 42` | `artifacts/reports/`, `stream/replay.json` | Entity investigation, Stream replay |

The live-chain model is trained separately (section 4, *Train the live-chain
model*), because it needs the Bitcoin test network.

### 5.3 Check that a rebuild is identical

```bash
docker run --rm -v "${PWD}/data:/app/data" ict3214-sa-2:latest python scripts/build_data.py --verify
```

This builds the graph twice and prints `IDENTICAL` when the two builds match
byte for byte. The graph's fingerprint is shown on the Overview and Reproduce
pages; two machines with the same fingerprint are working on the same data.

### 5.4 Run the tests

```bash
docker run --rm -v "${PWD}/tests:/app/tests" -v "${PWD}/pyproject.toml:/app/pyproject.toml" ict3214-sa-2:latest python -m pytest -q
```

---

## 6. Running without Docker

Python 3.11 or 3.12 is required.

```bash
python -m venv .venv
```

```bash
.venv\Scripts\activate
```

```bash
pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cpu
```

```bash
pip install -r requirements.lock
```

```bash
pip install -e .
```

Then the scripts run directly, for example `python scripts/demo.py --seed 42`,
and the dashboard starts with:

```bash
python -m bfp.dashboard.serve
```

The live demo needs Docker for the Bitcoin node; every other page works from
the artifacts.

---

## 7. Configuration

All batch settings are in `configs/default.yaml` (the live chain's settings are
environment variables, see section 4, "Settings"). The ones you are most likely
to change:

| Key | Default | Effect |
|---|---|---|
| `seed` | `42` | Global random seed |
| `data.dataset` / `data.feature_set` | `elliptic++` / `elliptic` | Source files, and the 165 original Elliptic features (`all` adds Elliptic++'s 17 extra ones) |
| `split.t_train_end` / `split.t_val_end` | `29` / `34` | Temporal split: train 1 to 29, validation 30 to 34, test 35 to 49 (the same test set as Weber et al.) |
| `detect.train_graph` / `detect.train_split` | the SMOTE-augmented graph | Training data for the headline results; point both at `artifacts/graph` / `artifacts/splits` for real data only |
| `detect.refit_train_val` | `true` | Refit each model on train+validation (steps 1 to 34) with the settings validation chose, before the test |
| `stream.window_unit` | `time_steps` | `time_steps` for replaying Elliptic, `seconds` for a source with real timestamps |
| `stream.window_steps` | `3` | Window length when the unit is `time_steps` |
| `stream.window_size_seconds` | `3600` | Window length when the unit is `seconds` |
| `stream.latency_budget_ms` | `2000` | Per-batch budget. Going over it puts the scorer into degraded mode (a wider batching interval) until a batch fits again |
| `stream.operating_threshold` | `0.5` | Scores at or above this value become alerts and go to attribution (the Stream replay uses the detector's own tuned threshold) |
| `address.strict_address_format` | `false` | Set to `true` only for datasets with real addresses |
| `synth.mmd_max` / `synth.wasserstein_max` | `0.1` | Acceptance thresholds for synthetic data |

The streaming scorer's design (windows, latency budget, degraded mode) is in
`docs/STREAMING.md`.

---

## 8. Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `Docker is not running` | Start Docker Desktop and wait until it reports *running* |
| The first start takes very long | The image is being built (PyTorch is about 200 MB). Later starts take seconds |
| A page says *(no data)* or *Stage unavailable* | Its result file is missing. The page names the script; `scripts/reproduce.sh` writes all of them |
| Live chain says *Monitor offline* | The live containers are not running. Run the start script; check **Demo control → Logs → Monitor** |
| **Start attack** is greyed out | A campaign is already running, or the simulator is down (see Demo control) |
| Attacks keep starting by themselves | Automatic campaigns run every 40 blocks. Press **Stop attack**: it ends the current one and turns them off until the next start |
| The page keeps changing while you read | Press **Pause updates** (top of Live chain and Demo control); Streamlit's top-bar Stop does not pause it |
| No alerts after an attack | Wait for the next block (about 5 seconds). If the banner never appears, check the Simulator log |
| Demo control says *Ops agent not running* | Start with the start script rather than `docker compose up dashboard` alone |
| `train-live` says the demo chain is running | Both chains use port 18443. Run the stop command first |
| Port 8501 or 18443 is in use | Another program holds the port. Stop it, or stop an older copy of this stack |
| The block explorer fails to build | It is built from GitHub. Start with `-NoExplorer` (`--no-explorer`); transaction ids are then shown as text |
| Feed downloads fail with a certificate error | Run `fetch_data.py` inside the project image as shown in 5.1, not with the host's Python |
| Batch pages changed after a start | The batch demo refreshed the forensic reports, as intended. Demo control shows when it finished |
| A script fails with `$'\r': command not found` | A shell script was saved with Windows line endings. `git checkout -- scripts/*.sh` restores them |

---

## 9. Limitations to keep in mind

- **Attribution coverage is low by nature.** Only 11 of the roughly 12,800
  valid feed addresses appear among the dataset's 822,942 wallets, so most
  alerts cannot be named. The pipeline reports them as unattributed instead of
  guessing.
- **Detection degrades after time step 43.** A dark market shut down and
  illicit behaviour changed; every detector trained on earlier data misses most
  of what follows. Stream replay shows it step by step.
- **The live demo is a simulation.** Its laundering patterns are the ones the
  rules were written for and the ones the trained model learned, so its
  precision and recall show that the pipeline works end to end. They are not a
  claim about real-world accuracy. The trained model in particular has learned
  this simulator's campaign shape, including its typical amounts.
- **The trained live model raises false alarms the rules do not.** On the demo
  chain it caught 218 of 220 attacker addresses without any feed information,
  with 36 false alarms: ordinary wallets' change chains look like peel chains.
  The Live chain page shows each detector separately (`docs/LIVE_DEMO.md`,
  section 4).
- **The Random Forest scores 0.72 test AUPRC in the pinned Docker image.** A
  result file produced earlier in another environment recorded 0.78 for the
  same data and code; the difference was not traced. Quote the number your own
  run of `scripts/reproduce.sh` prints.
- **Wallet features carry some look-ahead.** Several Elliptic++ wallet features
  are lifetime aggregates computed by the dataset's authors over the full
  history.
- **Elliptic2 is supported by the builder but was not used.** It has to be
  requested from Elliptic and is not part of this submission's results.

More detail: `docs/DATA.md` (data dictionary), `docs/SYNTH.md` (generators),
`docs/ATTRIBUTION.md` (attribution and explanation), `docs/STREAMING.md`
(streaming scorer), `docs/LIVE_DEMO.md` (live demo design and presentation
script).
