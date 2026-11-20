# Blockchain Forensics Pipeline (`bfp`)

ICT3214 Security Analytics - Coursework 2.
An explainable ML pipeline: **Detect -> Attribute -> Explain** on the Bitcoin
transaction graph, with threat-intelligence attribution, synthetic-data
augmentation, real-time streaming, and a dashboard.

> **Start with [`docs/USER_MANUAL.md`](docs/USER_MANUAL.md)**: install, run the
> dashboard and the live demo, what every page shows, and how to reproduce every
> number. The rest of this README is the team's working document (package layout
> and ownership).
>
> The shared `bfp.contracts` package is the contract every other package depends
> on: import from it, and do not edit it without telling the team.
>
> This folder (`ICT3214-SA-2/`) is the repository root. All paths below are
> relative to it, and all commands are run from here (it already contains
> `pyproject.toml`, `bfp/`, `tests/`, etc.) - there is no nested project folder.

## Before you code: dataset address check (Members 1 & 5)

The original Elliptic dataset **anonymises transaction ids**, so it may contain
no real Bitcoin addresses to match against the CTI feeds. Confirm what
Elliptic/Elliptic++/Elliptic2 actually expose **first**. If addresses are
anonymised, demonstrate attribution on a small **real-address subgraph** built
from the Ransomwhere/OFAC feeds (pull their transactions via a public
block-explorer API), while detection stays benchmarked on Elliptic. The address
canonicaliser tolerates opaque ids by default (`address.strict_address_format:
false` in `configs/default.yaml`). Do this address check before building the attribution demo.

## Quick start (venv)

Run from the repository root (the folder containing this README):

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows PowerShell
pip install -e .[dev]            # core + pytest/hypothesis
# add your package's extras as needed, e.g.:
#   pip install -e .[graphml]    # torch + PyG (detect, stream)
#   pip install -e .[synth]      # SDV (synth)
#   pip install -e .[attribution]# stix2 (attribute)
#   pip install -e .[ui]         # streamlit (dashboard)
pytest                           # full suite (249 tests; needs every extra installed)
```

If `python` is not a full CPython on your machine, use your interpreter
explicitly, e.g. `py -3.11 -m venv .venv` on Windows.

## Run with Docker (reproducible)

One CPU-only image (`Dockerfile`, pinned by `requirements.lock`) runs everything:

```bash
powershell -ExecutionPolicy Bypass -File scripts\docker.ps1 start   # everything, opens the dashboard
docker compose up            # batch demo + dashboard only (no live chain), on :8501
```

Rebuild every batch result from the raw data with `scripts/reproduce.sh` (inside
the image; see the user manual, section 5). The one project image includes
everything, the synthetic-data libraries (SDV, matplotlib) too.

**Data.** Both graphs are built from the public Elliptic++ files
(`configs/default.yaml`: `dataset: elliptic++`): the same 203,769 transactions,
links, labels and time steps as the Kaggle Elliptic release, plus 17
de-anonymised features, so the build needs no Kaggle login.
`data/raw/MANIFEST.json` lists every raw file the build reads.

Keep the venv route above as well - markers may not have Docker.

## Live demo: real-time detection on a local Bitcoin chain

A Docker profile runs a private Bitcoin **regtest** node with simulated licit
traffic and an on-demand ransomware laundering campaign (peel chain → fan-out →
sweep → exchange cash-out). A monitor scores every block live through the
existing scorer, attribution, STIX, fund-flow and report stages, shown on the
dashboard's **Live chain** page. No real funds; the CTI entry is simulated.

Two detectors score every address: hand-written **rules** (laundering typologies
+ closeness to a CTI-listed address) and a **trained model**, a Random Forest
fitted on labelled data that a separate simulation generated
(`scripts\docker.ps1 train-live`, `scripts/train_chain_detector.py`). The model
sees behaviour only, never the feed, so it still flags a campaign when the feed
is late (`BFP_FEED_DELAY`).

```bash
powershell -ExecutionPolicy Bypass -File scripts\docker.ps1 start   # batch demo + dashboard + live chain
powershell -ExecutionPolicy Bypass -File scripts\docker.ps1 stop    # stop + remove containers (chain kept)
```
(WSL / macOS: `scripts/docker.sh start|stop`.)

`start` opens **http://localhost:8501/demo-control**: buttons to **Start attack** and
**Reset live chain** (deletes the chain; the next start begins a fresh one),
plus the status and logs of every component. The batch demo runs once in the
background (~5 min); its progress shows there too. Watch an attack on
**Live demo → Live chain**. Runbook, design, results and a presentation script:
[`docs/LIVE_DEMO.md`](docs/LIVE_DEMO.md).

## User manual

How to install, run (Docker or venv) and use every dashboard page:
[`docs/USER_MANUAL.md`](docs/USER_MANUAL.md).

## Package layout

All paths are relative to this repository root (`ICT3214-SA-2/`):

```
pyproject.toml   installable package `bfp` (this repo is the root)
bfp/
  contracts/   SHARED, implemented. Frozen data models + Protocols. Import only from here.
  data/        Member 1  - graph build, temporal split, address_index
  synth/       Member 2  - SMOTE / GraphSMOTE / CTGAN / TVAE / DiGress + MMD/Wasserstein
  detect/      Members 3 & 4 - RF/IsoForest, GraphSAGE | Temporal GNN, Subgraph-Contrastive, compare
  eval/        Member 6  - shared evaluation harness (AUPRC primary)
  attribute/   Member 5  - feed matching, actor clustering, ATT&CK, STIX 2.1
  explain/     Member 5  - SubgraphX/GNNExplainer, fund-flow tracing, forensic report, offline queue
  stream/      Member 6  - streaming sliding-window scorer
  chain/       live demo - regtest RPC client, incremental address graph, rule detector,
                           trained detector (learned.py), simulator, monitor
  dashboard/   Member 6  - Streamlit app: app.py (shell + navigation), common.py (artifact
                           loaders, glossary, helpers), views/ (one module per page:
                           overview, models, stream, synth, entities, wallets, feeds, live,
                           control, reproduce), pages.py (re-exports all of it)
configs/       default.yaml (seed, data, split cut points, address/synth/stream/explain settings)
scripts/       demo.py (one-command reproducible demo), fetch_data.py (download datasets + feeds),
               build_data.py (Member 1 rebuild), run_synth.py (Member 2 generate + validate),
               train_detect.py, train_wallet_detector.py, run_attribution.py,
               train_chain_detector.py (live-chain model), reproduce.sh (all batch steps),
               docker.ps1 / docker.sh (start | stop | train-live)
docs/          USER_MANUAL.md (start here), DATA.md (Member 1), SYNTH.md (Member 2),
               ATTRIBUTION.md (Member 5), LIVE_DEMO.md, report/section_III_data.md
artifacts/     generated outputs (graph/, splits/, checkpoints/, synth/, results/, reports/) - gitignored
tests/         conftest fixtures, unit/integration tests + per-package property tests
Dockerfile, docker-compose.yml, requirements.lock   reproducible-run scaffolding
.github/workflows/ci.yml                             runs pytest on push/PR
```

## Who owns what - exact deliverables

All packages below are implemented and tested. Each one depends only on the
shared `bfp.contracts` types. The tables list, per member, the **files they
implemented**, the **config keys** they own, and the **external data/libraries**
used.

### Member 1 - `bfp.data` (data foundation; build FIRST)

| Implement (file) | What the class/function must do |
|---|---|
| `bfp/data/builder.py` | `GraphBuilderImpl.build(raw_dir, cfg) -> GraphArtifacts` - ingest raw CSVs, contiguous node ids, features/time_step/labels, provenance REAL, `validate_graph`, `SchemaError` on bad columns |
| `bfp/data/split.py` | `TemporalSplitterImpl.split(graph, rule) -> SplitAssignment` - temporal split, no leakage, `LeakageError` on bad cut points |
| `bfp/data/address.py` | `AddressCanonicalizerImpl.canonicalize(address)` (idempotent; tolerates opaque ids) + `build_index(graph, feeds) -> AddressIndex`; write `artifacts/address_index.parquet` |

- **Produces (artifacts):** `artifacts/graph/`, `artifacts/splits/`, `artifacts/address_index.parquet`
- **Config keys you own:** `seed`, `split.t_train_end`, `split.t_val_end`, `address.strict_address_format`
- **Tests:** `tests/properties/test_data_properties.py`
- **Run:** `python scripts/fetch_data.py` then `python scripts/build_data.py` (no data yet? `python -m bfp.data.mock --out data/mock`). Full docs, artifact layout and data dictionary: [`docs/DATA.md`](docs/DATA.md)
- **Split changed to 29/34** (train 1-29, val 30-34, test 35-49) so the test set equals Weber et al.'s and illicit F1 is comparable with 0.796
- **External data:** [Elliptic (Kaggle)](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set) - [Elliptic++ (GitHub)](https://github.com/git-disl/EllipticPlusPlus) - [Elliptic2 (arXiv:2404.19109)](https://arxiv.org/abs/2404.19109)

### Member 2 - `bfp.synth` (synthetic data; after Member 1)

| Implement (file) | What the class/function must do |
|---|---|
| `bfp/synth/generators.py` | `SmoteGenerator`, `GraphSmoteGenerator`, `CtganGenerator`, `TvaeGenerator`, `DiGressGenerator` - each `fit`/`generate`; stamp every row `Provenance.SYNTHETIC`; raise if `generate` before `fit`; never emit a real held-out row |
| `bfp/synth/validate.py` | `DistributionValidatorImpl.mmd(...)`, `.wasserstein1(...)` on degree + clustering-coefficient distributions |

- **Produces (artifacts):** `artifacts/synth/` (augmented sets with provenance flags), a validation report (MMD/Wasserstein tables)
- **Config keys you own:** `synth.mmd_max`, `synth.wasserstein_max`
- **Tests:** `tests/properties/test_synth_properties.py`
- **Run:** `pip install -e .[synth]` then `python scripts/run_synth.py`; Members 3/4 load `artifacts/synth/<method>/graph` + `splits`. Docs: [`docs/SYNTH.md`](docs/SYNTH.md); report draft: [`docs/report/section_III_data.md`](docs/report/section_III_data.md)
- **External libraries/sources:** [imbalanced-learn SMOTE](https://imbalanced-learn.org) - [SDV CTGAN/TVAE](https://docs.sdv.dev) - [GraphSMOTE (arXiv:2103.08826)](https://arxiv.org/abs/2103.08826) - [DiGress (arXiv:2209.14734)](https://arxiv.org/abs/2209.14734) - [AMLSim](https://github.com/IBM/AMLSim) - [IBM IT-AML / AMLworld (arXiv:2306.16424)](https://arxiv.org/abs/2306.16424)

### Member 3 - `bfp.detect` baseline + static (after Members 1, 2, 6)

| Implement (file) | What the class/function must do |
|---|---|
| `bfp/detect/baseline.py` | `RandomForestDetector`, `IsolationForestDetector` - classical baseline/control; class-weighted; `fit`/`score`/`save`/`load` |
| `bfp/detect/graphsage.py` | `GraphSageDetector` - static GNN; class-weighted / focal loss; `fit`/`score`/`save`/`load` |

- Both subclass `bfp/detect/base.py` `BaseDetector` (implements `DetectorInference`). Do NOT change the base signatures.
- **Produces (artifacts):** `artifacts/checkpoints/<model>/`, and an `EvaluationResult` per model to `artifacts/results/*.json`
- **Config keys you own:** `detect.random_forest`, `detect.graphsage`
- **Tests:** `tests/properties/test_detect_properties.py` (shared with Member 4 - coordinate)
- **External libraries:** [scikit-learn](https://scikit-learn.org) - [PyTorch Geometric (GraphSAGE)](https://pytorch-geometric.readthedocs.io)

### Member 4 - `bfp.detect` temporal + subgraph + comparison (after Members 1, 2, 6)

| Implement (file) | What the class/function must do |
|---|---|
| `bfp/detect/temporal.py` | `TemporalGnnDetector` (TGN/TGAT) - dynamic GNN; focal loss; `fit`/`score`/`save`/`load` |
| `bfp/detect/subgraph_contrastive.py` | `SubgraphContrastiveDetector` - SOTA target; focal loss; `fit`/`score`/`save`/`load` |
| `bfp/detect/compare.py` | `compare_models(graph, split) -> DetectorInference` - train/evaluate all four via the shared `Evaluator` on identical splits; export the **winning detector** |

- **Produces (artifacts):** `artifacts/checkpoints/`, the 4-model comparison table, the winning-detector checkpoint handed to Members 5 & 6
- **Config keys you own:** `detect.temporal_gnn`, `detect.subgraph_contrastive`
- **Tests:** `tests/properties/test_detect_properties.py` (shared with Member 3)
- **External libraries/sources:** [PyG-Temporal](https://pytorch-geometric-temporal.readthedocs.io) - [Elliptic2 (arXiv:2404.19109)](https://arxiv.org/abs/2404.19109) - [Subgraph contrastive (doi:10.3390/e26030211)](https://doi.org/10.3390/e26030211) - [TGN (arXiv:2006.10637)](https://arxiv.org/abs/2006.10637) - [EvolveGCN (arXiv:1902.10191)](https://arxiv.org/abs/1902.10191)

### Member 5 - `bfp.attribute` + `bfp.explain` (after the winning detector)

| Implement (file) | What the class/function must do |
|---|---|
| `bfp/attribute/feeds.py` | `FeedMatcherImpl.match(...)` - honest matching; hit iff canonical key byte-equals a validated feed entry; schema-validate feeds |
| `bfp/attribute/cluster.py` | `ActorClustererImpl.cluster(...)` - group into actors; `unattributed` when no feed match |
| `bfp/attribute/attack.py` | `AttackMapperImpl.map_techniques(...)` - map to MITRE ATT&CK ids; none when no criteria met |
| `bfp/attribute/stix.py` | `StixExporterImpl.export(...)` - schema-valid STIX 2.1 bundle; `StixValidationError` on invalid |
| `bfp/explain/queue.py` | `ExplanationQueue.enqueue(...)` + worker - offline/async, 10000-cap, never blocks detection |
| `bfp/explain/explainer.py` | `SubgraphXExplainer` (primary) + `GnnExplainerBaseline` (fallback) - connected subgraph + fidelity/sparsity |
| `bfp/explain/flow.py` | `FundFlowTracerImpl.trace(...)` - fund-flow paths within <=5 hops |
| `bfp/explain/report.py` | `ForensicReporterImpl.render(...)` - verdict + attribution + ATT&CK + STIX ref + path + fidelity/sparsity |

- **Consumes:** winning detector (`DetectorInference`) from Member 4, `address_index` from Member 1
- **Produces (artifacts):** `artifacts/reports/` (STIX bundles + forensic reports)
- **Tests:** `tests/properties/test_attribute_properties.py`, `tests/properties/test_explain_properties.py`
- **Run:** `pip install -e .[attribution]` then `python scripts/run_attribution.py` (add `--scores <npy> --reports N` once the detector lands). Docs + real-data coverage: [`docs/ATTRIBUTION.md`](docs/ATTRIBUTION.md)
- **External libraries/sources:** [OFAC SDN](https://ofac.treasury.gov) - [Ransomwhere (doi:10.5281/zenodo.6512122)](https://doi.org/10.5281/zenodo.6512122) - [CryptoScamDB](https://cryptoscamdb.org) - [MITRE ATT&CK](https://attack.mitre.org) - [STIX 2.1 (OASIS)](https://docs.oasis-open.org/cti/stix/v2.1/stix-v2.1.html) - [python-stix2](https://stix2.readthedocs.io) - [SubgraphX (arXiv:2102.05152)](https://arxiv.org/abs/2102.05152) - [GNNExplainer (arXiv:1903.03894)](https://arxiv.org/abs/1903.03894)

### Member 6 - `bfp.eval` + `bfp.stream` + `bfp.dashboard` (eval EARLY; stream/dashboard last)

| Implement (file) | What the class/function must do |
|---|---|
| `bfp/eval/evaluator.py` | `EvaluatorImpl.evaluate(y_true, y_score) -> EvaluationResult` - ONE code path for all detectors; AUPRC primary + P/R/F1 @ p95-p99 + attribution + timing; raise on bad input |
| `bfp/stream/scorer.py` | `StreamingScorerImpl.ingest(...)`, `.score_window(t)` - sliding-window; window unit per config; out-of-order reject; 2000 ms budget + degraded mode; forward above-threshold to Feed_Matcher |
| `bfp/dashboard/app.py` | `main()` shell + page router over `PAGES` |
| `bfp/dashboard/pages.py` | `overview`, `model_comparison`, `live_stream`, `entity_investigation`, `fund_flow_view`, `synthetic_validation`, `downloads` - read precomputed `artifacts/` only |

- **`bfp.eval` is needed EARLY** (Members 3 & 4 depend on it). Build it right after Member 1.
- **Config keys you own:** `stream.window_unit`, `stream.window_steps`, `stream.window_size_seconds`, `stream.latency_budget_ms`, `stream.operating_threshold`
- **Tests:** `tests/properties/test_eval_properties.py`, `tests/properties/test_stream_properties.py`
- **External libraries/sources:** [PyG-Temporal (arXiv:2104.07788)](https://arxiv.org/abs/2104.07788) - [Streamlit](https://streamlit.io)
