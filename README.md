# Blockchain Forensics with Threat Intelligence

[![CI](https://github.com/aq1608/ICT3214-SA-2/actions/workflows/ci.yml/badge.svg)](https://github.com/aq1608/ICT3214-SA-2/actions/workflows/ci.yml)

*ICT3214 Security Analytics · Coursework 2*

Criminals launder money through Bitcoin by moving it through chains of addresses
until it reaches an exchange. This project is an **explainable, reproducible
pipeline** that turns a model's risk score into evidence an investigator can act
on:

1. **Detect.** Score every transaction for money laundering with classical ML and
   graph neural networks, under heavy class imbalance.
2. **Attribute.** Match flagged wallets against threat-intelligence feeds (OFAC
   SDN, Ransomwhere, CryptoScamDB), group them into actors, map their behaviour
   to MITRE ATT&CK and export STIX 2.1.
3. **Explain.** Show why something was flagged and where the money went: an
   explanation subgraph, a fund-flow trace and a written forensic report.

On top of this: synthetic data for the rare illicit class, a real-time
streaming scorer, a Streamlit dashboard, and a **live demo** where the whole loop
runs on a private Bitcoin chain as blocks are mined.

![Dashboard: About the project](shots/about_full.png)

---

## Results at a glance

All detection numbers are on the **illicit class** of the Elliptic++ transaction
graph. The models were trained on time steps 1–29, the winner was chosen on
validation (steps 30–34), and the test set is steps 35–49, the same test window
as Weber et al. (2019).

| Detector | Val AUPRC | Test AUPRC | Test best-F1 |
|---|---|---|---|
| **Random Forest (selected)** | **0.986** | **0.803** | **0.808** |
| Subgraph-contrastive GNN | 0.902 | 0.573 | 0.535 |
| GraphSAGE | 0.846 | 0.562 | 0.548 |
| GAT (rolling) | 0.917 | 0.531 | 0.551 |
| Temporal GNN | 0.785 | 0.426 | 0.447 |
| Isolation Forest (unsupervised) | 0.096 | 0.036 | 0.001 |
| *Weber et al. 2019, published* | | | *RF 0.796 · GCN 0.418* |

Full table (10 models, per-period breakdown): [`artifacts/results/comparison.md`](artifacts/results/comparison.md).

What the results show:

- **Random Forest beats every GNN** on these features, matching the published
  finding. At its fixed operating threshold (0.5), its test F1 is 0.751.
- **Concept drift is the main limitation.** After the dark-market shutdown at
  step 43, illicit F1 falls from 0.83 (steps 35–42) to 0.03 (steps 43–49).
  Every model fails there.
- **Synthetic data:** the closest generator (SMOTE) is as near to held-out real
  data as real data is to itself, but adding it barely changed validation
  AUPRC (−0.003): no real gain, no harm.
- **Real time:** the 16,670-transaction test period replayed as a stream scores
  in about 90 ms per batch, against a 2,000 ms budget.
- **Attribution:** only 11 of 822,942 Elliptic++ wallets appear in the CTI feeds
  (9 named actors). Most feed entries are newer than the dataset, so we report
  flagged clusters as unattributed instead of forcing a match, and show the
  attribution stage working in full on the live chain.

---

## Architecture

```mermaid
flowchart TD
    raw[Elliptic++ CSVs<br/>OFAC · Ransomwhere · CryptoScamDB] --> data[1 · Data build<br/>graph · temporal split · address index]
    data --> synth[2 · Synthetic data<br/>SMOTE · GraphSMOTE · CTGAN · TVAE · DiGress]
    data --> detect
    synth --> detect[3 · Detect + evaluate<br/>RF · Isolation Forest · GNNs<br/>one evaluator, AUPRC]
    detect --> attribute[4 · Attribute<br/>feed match · actor clusters<br/>ATT&CK · STIX 2.1]
    detect --> stream[Stream replay<br/>sliding window, 2,000 ms budget]
    attribute --> explain[5 · Explain<br/>SubgraphX · fund flow<br/>forensic reports]
    explain --> art[(artifacts/)]
    stream --> art
    subgraph live [Live demo · Docker profile]
        node[bitcoind regtest<br/>1 block / 5 s] <--> sim[Simulator<br/>licit traffic + attacks]
        node --> mon[Monitor<br/>rules + trained model]
    end
    mon --> art
    art --> dash[Streamlit dashboard<br/>reads artifacts only]
```

The batch pipeline writes everything to `artifacts/`. The dashboard only reads
those files and never trains or scores, so it starts quickly and stays stable in
a presentation.

---

## Quick start

The dashboard and demo read precomputed files in `artifacts/`. If your copy
does not have them, see [Data artifacts](docs/USER_MANUAL.md#data-artifacts) in
the user manual for the download, or how to rebuild them from the raw data.

**Option A: Docker (recommended, includes the live demo)**

```powershell
powershell -ExecutionPolicy Bypass -File scripts\docker.ps1 start   # Windows
```
```bash
scripts/docker.sh start                                              # WSL / macOS / Linux
```

This builds one CPU-only image, runs the batch pipeline once (about 5 minutes),
starts the live chain and opens the dashboard at <http://localhost:8501/demo-control>.
Stop everything with `docker.ps1 stop` (or `docker.sh stop`).

**Option B: Python 3.11 or 3.12**

```powershell
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.lock
pip install -e .[dev]
python scripts/demo.py --seed 42        # run the pipeline
python -m bfp.dashboard.serve           # dashboard on http://localhost:8501
pytest                                  # test suite
```

The live chain needs Docker. Everything else works in a venv.

**Full guide:** [`docs/USER_MANUAL.md`](docs/USER_MANUAL.md) covers installation, every
dashboard page, configuration and troubleshooting.

---

## Live demo

![Live chain page during a campaign](docs/live_demo/01_campaign_in_progress.jpg)

A private Bitcoin **regtest** node mines a block every 5 seconds. A simulator
sends ordinary payments and, on demand, a ransomware laundering campaign (peel
chain → mules → consolidation → exchange cash-out). A monitor scores every new
block through the same Attribute and Explain stages and the dashboard shows each
alert as it happens.

Two detectors run side by side:

- **Rules + anomaly**: laundering typologies, closeness to a CTI-listed address
  and an Isolation Forest anomaly score. Precise,
  but they depend on the feed.
- **Trained model**: a Random Forest fitted on a separate simulated chain. It sees
  behaviour only, never the feed, so it still catches a campaign when the feed
  is late (`BFP_FEED_DELAY`), at the cost of more false alarms.

Latest measured run (25 Nov 2026, 101 campaigns, block height 4,518):

| Detector | Attacker addresses caught | False alarms | Precision | Recall |
|---|---|---|---|---|
| Rules + anomaly | 2,021 / 2,021 | 2 | 0.999 | 1.000 |
| Trained model | 1,979 / 2,021 | 286 | 0.874 | 0.979 |
| Either (what the monitor alerts on) | 2,021 / 2,021 | 288 | 0.875 | 1.000 |

Mean block latency was about 193 ms against a 2,000 ms budget.

No real funds are involved, and the CTI entry (`DemoLocker (simulated)`) is
labelled as simulated everywhere. These results show that the pipeline works
end to end. They are **not** a real-world accuracy claim. Runbook, design and
measured results: [`docs/LIVE_DEMO.md`](docs/LIVE_DEMO.md).

---

## Data and reproducibility

- **Data.** [Elliptic++](https://github.com/git-disl/EllipticPlusPlus): 203,769
  transactions and 234,355 payment links over 49 two-week time steps (the same
  transactions as the Kaggle Elliptic release, plus de-anonymised features), and
  822,942 wallet addresses. [`data/raw/MANIFEST.json`](data/raw/MANIFEST.json)
  lists every raw file the build reads. Details: [`docs/DATA.md`](docs/DATA.md).
- **No leakage.** Splits are by time. Scalers, imputers and synthetic generators
  are fitted on the training window only, and validation and test stay 100% real.
- **Pinned environment.** One Docker image, pinned by
  [`requirements.lock`](requirements.lock).
- **Fixed seeds.** Seeds are fixed, and the data build is verified
  byte-identical (`build_data.py --verify`). Model training is not guaranteed to
  repeat bit for bit across machines.
  `scripts/reproduce.sh` rebuilds every batch result from the raw data.
- **Tested.** Unit, integration and Hypothesis property tests in [`tests/`](tests),
  run by CI on every push.

---

## Repository layout

```
bfp/                  installable Python package
  contracts/          shared frozen data models + Protocols every package depends on
  data/               graph build, temporal split, address canonicalisation/index
  synth/              synthetic generators + MMD / Wasserstein / C2ST validation
  detect/             Random Forest, Isolation Forest, GraphSAGE, GCN, GAT,
                      temporal GNN, subgraph-contrastive; model comparison
  eval/               shared evaluator (AUPRC primary)
  attribute/          feed matching, actor clustering, ATT&CK mapping, STIX 2.1
  explain/            SubgraphX / GNNExplainer, fund-flow tracing, forensic reports
  stream/             sliding-window streaming scorer
  chain/              live demo: regtest client, rule + learned detectors, simulator, monitor
  dashboard/          Streamlit app (one module per page in views/)
  pipeline.py         end-to-end batch pipeline
configs/default.yaml  seed, dataset, split cut points, and per-stage settings
scripts/              demo.py, fetch/build data, training, attribution, live chain,
                      reproduce.sh, docker.ps1 / docker.sh
docs/                 user manual and per-stage documentation
artifacts/            checkpoints, results, reports (generated)
tests/                unit, integration and property-based tests
Dockerfile, docker-compose.yml, requirements.lock
```

---

## Documentation

| Document | Contents |
|---|---|
| [User manual](docs/USER_MANUAL.md) | Install, run, and use every dashboard page |
| [Data](docs/DATA.md) | Sources, build steps, artifact layout, data dictionary |
| [Synthetic data](docs/SYNTH.md) | Generators and statistical validation |
| [Attribution & explainability](docs/ATTRIBUTION.md) | Feed matching, clustering, ATT&CK, STIX, explainers, coverage |
| [Streaming](docs/STREAMING.md) | Sliding-window scorer and latency budget |
| [Live demo](docs/LIVE_DEMO.md) | Regtest design, runbook, measured results, presentation script |
| [Dashboard walkthrough](docs/DASHBOARD_WALKTHROUGH.md) | What every figure and chart shows |

---

## References

**Datasets and threat intelligence**
- Weber et al., *Anti-Money Laundering in Bitcoin* (Elliptic), 2019 · [Kaggle](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set)
- Elmougy & Liu, *Elliptic++*, 2023 · [GitHub](https://github.com/git-disl/EllipticPlusPlus)
- Bellei et al., *Elliptic2* · [arXiv:2404.19109](https://arxiv.org/abs/2404.19109)
- [OFAC SDN list](https://ofac.treasury.gov) · [Ransomwhere](https://doi.org/10.5281/zenodo.6512122) · [CryptoScamDB](https://cryptoscamdb.org)
- [MITRE ATT&CK](https://attack.mitre.org) · [STIX 2.1 (OASIS)](https://docs.oasis-open.org/cti/stix/v2.1/stix-v2.1.html)

**Methods**
- GraphSMOTE · [arXiv:2103.08826](https://arxiv.org/abs/2103.08826)
- DiGress · [arXiv:2209.14734](https://arxiv.org/abs/2209.14734)
- CTGAN / TVAE · [SDV](https://docs.sdv.dev)
- TGN · [arXiv:2006.10637](https://arxiv.org/abs/2006.10637)
- EvolveGCN · [arXiv:1902.10191](https://arxiv.org/abs/1902.10191)
- Subgraph contrastive learning · [doi:10.3390/e26030211](https://doi.org/10.3390/e26030211)
- SubgraphX · [arXiv:2102.05152](https://arxiv.org/abs/2102.05152)
- GNNExplainer · [arXiv:1903.03894](https://arxiv.org/abs/1903.03894)
- IBM AMLworld · [arXiv:2306.16424](https://arxiv.org/abs/2306.16424)

**Software:** [scikit-learn](https://scikit-learn.org) · [PyTorch Geometric](https://pytorch-geometric.readthedocs.io) · [imbalanced-learn](https://imbalanced-learn.org) · [python-stix2](https://stix2.readthedocs.io) · [Streamlit](https://streamlit.io) · [Bitcoin Core](https://bitcoincore.org)
