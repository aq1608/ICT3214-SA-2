# User manual: Blockchain Forensics with Threat Intelligence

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
project image. Python 3.11 or 3.12 with a virtual environment also works
(section 6).

**What is in the submission**

| Folder | Contents |
|---|---|
| `bfp/` | The pipeline package: `data`, `synth`, `detect`, `eval`, `attribute`, `explain`, `stream`, `chain` (live demo), `dashboard` |
| `scripts/` | Command-line entry points (fetch, build, train, demo, start/stop) |
| `configs/default.yaml` | Every setting: dataset, split, thresholds, generators |
| `artifacts/` | Precomputed results the dashboard reads (see *Data artifacts* below) |
| `data/raw/MANIFEST.json` | Source URL and SHA-256 of every raw file. The raw files themselves are downloaded (section 5) |
| `tests/` | The test suite |
| `docs/` | This manual, the data dictionary and the design notes |

### Data artifacts

The dashboard and `scripts/demo.py` read precomputed files from `artifacts/`:
`graph/`, `splits/`, `synth/`, `wallets/`, `checkpoints/`, `results/` and so on.
If your copy does not have them, either:

- **Download them from the GitHub release**
  [`data-v1`](https://github.com/aq1608/ICT3214-SA-2/releases/tag/data-v1)
  (about 900 MB in total), or
- **rebuild them from the raw data** (section 5).

| Release file | Size | Contents |
|---|---|---|
| `artifacts-data-results.zip` | 297 MB | Graph, splits, wallet graph, address and feed indexes, wallet scores, data report, every `results*/` folder, the stream replay and the last live-chain state |
| `artifacts-checkpoints.zip` | 308 MB | The trained detectors (`checkpoints/`), including the selected winner and the live-chain model |
| `artifacts-synth-reports.zip` | 299 MB | The synthetic training sets (`synth/`) and the forensic reports and STIX bundles (`reports/`) |
| `raw-feeds-snapshot.zip` | 4.5 MB | The threat-feed files the results were built from, plus `data/raw/MANIFEST.json` |
| `SHA256SUMS.txt` | 1 KB | A SHA-256 checksum for each zip |

Put the downloaded files in the repository root, then check and unpack them.
Each zip already contains its `artifacts/` (or `data/raw/`) folder, so do not
create one first.

```powershell
Get-FileHash *.zip -Algorithm SHA256        # compare with SHA256SUMS.txt
```

```powershell
Get-ChildItem *.zip | ForEach-Object { tar -xf $_.FullName }
```

(On macOS / Linux: `sha256sum -c SHA256SUMS.txt`, then `for z in *.zip; do unzip -o "$z"; done`.)

The fingerprint at the top of `artifacts/data_report.md` must start with
`d07a1eec7eb8ae93`; `scripts/demo.py` refuses to run if it does not match.

The raw Elliptic++ files are **not** in the release: they belong to their
authors, and `scripts/fetch_data.py` downloads them from the authors' own folder
(section 5.1). The feed snapshot is included because the publishers update their
feeds, and fetching them again can shift the attribution counts slightly.

---

## 2. Quick start (about 10 minutes)

**Windows (PowerShell)**

```powershell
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

```powershell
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

**Model comparison.** Every detector side by side: Random Forest, Isolation
Forest and the graph neural networks (GraphSAGE, GCN, GAT, Temporal GNN and
Subgraph-contrastive GNN). The selected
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
| Rules + anomaly | Hand-written laundering patterns, how close an address is to one listed on the (simulated) threat feed, and an Isolation Forest anomaly score | Yes |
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

```powershell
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

```powershell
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
is written by one script. Seeds are fixed (42). The data build is verified byte-identical (5.3); model
training is not guaranteed to repeat bit for bit on other machines. The **Reproduce** page lists the same steps and shows how old each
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
  checksums and can shift the feed counts slightly. To reproduce the published
  numbers exactly, unzip `raw-feeds-snapshot.zip` from the
  [`data-v1` release](https://github.com/aq1608/ICT3214-SA-2/releases/tag/data-v1)
  first, then add `--skip-feeds` to the `fetch_data.py` command above so it
  downloads only Elliptic++ and keeps the snapshot. The Elliptic++ files do not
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

```powershell
py -3.12 -m venv .venv
```

```powershell
.venv\Scripts\activate
```

```powershell
pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cpu
```

```powershell
pip install -r requirements.lock
```

```powershell
pip install -e .[dev]
```

On macOS / Linux, activate with `source .venv/bin/activate` instead. Then the
scripts run directly, for example:

```powershell
python scripts/demo.py --seed 42
```

| Option | Default | Meaning |
|---|---|---|
| `--detector` | `random_forest` | Which detector to use. The benchmark winner is in `artifacts/checkpoints/winner.json` |
| `--seed` | `42` | Random seed. Seeds are fixed; only the data build is verified byte-identical |
| `--max-reports` | `25` | How many flagged transactions get a full forensic report |
| `--no-attribution` | off | Skip the feed matching / STIX stage |
| `--artifacts` / `--out` | `artifacts` | Input folder and output folder |

The dashboard starts with:

```powershell
python -m bfp.dashboard.serve
```

It listens on `127.0.0.1` only, so it is not reachable from other machines.
This is deliberate, because the Demo control page has a reset button.

Run the tests with `pytest`.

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
| `pip` fails on `torch-sparse` / `torch-scatter` | Your Python is 3.13 or newer. Use 3.11 or 3.12. Those packages aren't needed for the default setup |
| `python` has no `pip` (for example the MSYS2 or Windows Store stub) | Use the official CPython installer, then `py -3.12 -m venv .venv` |
| Dashboard shows "Page not found" on a deep link | Start it with `python -m bfp.dashboard.serve` rather than plain `streamlit run` |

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
- **The trained live model raises false alarms the rules do not.** In the 25 Nov 2026
  long run (101 campaigns) it caught 1,979 of 2,021 attacker addresses without
  any feed information, with 286 false alarms: ordinary wallets' change chains
  look like peel chains.
  The Live chain page shows each detector separately (`docs/LIVE_DEMO.md`,
  section 4).
- **The headline Random Forest score is 0.803 test AUPRC** (best illicit F1
  0.808; 0.751 at its fixed 0.5 threshold), from
  `artifacts/results/comparison.md`. It is trained on the SMOTE-augmented set
  and refit on steps 1 to 34. Training on real data only, or in another
  environment, gives a lower figure, so quote the number your own run of
  `scripts/reproduce.sh` prints.
- **Wallet features carry some look-ahead.** Several Elliptic++ wallet features
  are lifetime aggregates computed by the dataset's authors over the full
  history.
- **Elliptic2 is supported by the builder but was not used.** It has to be
  requested from Elliptic and is not part of this submission's results.

More detail: `docs/DATA.md` (data dictionary), `docs/SYNTH.md` (generators),
`docs/ATTRIBUTION.md` (attribution and explanation), `docs/STREAMING.md`
(streaming scorer), `docs/LIVE_DEMO.md` (live demo design and presentation
script).
