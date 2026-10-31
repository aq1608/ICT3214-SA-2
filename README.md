# Blockchain Forensics Pipeline (`bfp`)

ICT3214 Security Analytics - Coursework 2.
An explainable ML pipeline: **Detect -> Attribute -> Explain** on the Bitcoin
transaction graph, with threat-intelligence attribution, synthetic-data
augmentation, real-time streaming, and a dashboard.

> This repo is currently a **skeleton**. Every member fills in the stubs for
> their package. The shared `bfp.contracts` package is already implemented -
> import from it, do not edit it without telling the team (it is the contract
> everyone depends on).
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
pytest                           # contracts tests pass; member tests are skipped
```

If `python` is not a full CPython on your machine, use your interpreter
explicitly, e.g. `py -3.11 -m venv .venv` on Windows.

## Run with Docker (reproducible, once implemented)

A CPU-only `Dockerfile` and `docker-compose.yml` are scaffolded for a one-command
run. Member 6 fills `requirements.lock` with a pinned, tested dependency set and
uncomments the lock install in the `Dockerfile`. Then, from the repository root:

```bash
docker compose up            # `demo` regenerates artifacts/, `dashboard` serves on :8501
```

Keep the venv route above as well - markers may not have Docker.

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
  dashboard/   Member 6  - Streamlit app (app.py shell + pages.py: overview, model_comparison,
                           live_stream, entity_investigation, fund_flow_view,
                           synthetic_validation, downloads)
configs/       default.yaml (seed, split cut points, address/synth/stream/explain settings)
scripts/       demo.py (one-command reproducible demo), fetch_data.py (download datasets + feeds)
artifacts/     generated outputs (graph/, splits/, checkpoints/, synth/, results/, reports/) - gitignored
tests/         conftest fixtures + per-package property tests (skipped until implemented)
Dockerfile, docker-compose.yml, requirements.lock   reproducible-run scaffolding
.github/workflows/ci.yml                             runs pytest on push/PR
```

## Who owns what

| Member | Package(s)                       | Key deliverables |
|--------|----------------------------------|------------------|
| 1      | `bfp.data`                       | `GraphBuilderImpl`, `TemporalSplitterImpl`, `AddressCanonicalizerImpl` |
| 2      | `bfp.synth`                      | 5 generators (SYNTHETIC-stamped) + `DistributionValidatorImpl` |
| 3      | `bfp.detect` (baseline, graphsage)| `RandomForestDetector`, `IsolationForestDetector`, `GraphSageDetector` |
| 4      | `bfp.detect` (temporal, subgraph, compare) | `TemporalGnnDetector`, `SubgraphContrastiveDetector`, `compare_models` |
| 5      | `bfp.attribute`, `bfp.explain`   | feed/cluster/ATT&CK/STIX, SubgraphX+GNNExplainer, fund-flow, report |
| 6      | `bfp.eval`, `bfp.stream`, `bfp.dashboard` | `EvaluatorImpl`, `StreamingScorerImpl`, multi-page dashboard |

Everything you need to build your package is in this README, your stub's
signatures and docstrings, and the shared `bfp.contracts` types. Your individual
brief explains the methods and references for your stage.

## Rules for filling in stubs

1. **Import shared types only from `bfp.contracts`** - never from another
   member's package. This keeps packages decoupled and independently testable.
2. **Keep signatures, class names, and module paths stable.** Replace the
   `raise NotImplementedError(...)` body with your implementation; don't change
   the declared parameters or return types. If you genuinely need a contract
   change, raise it with the team so `bfp.contracts` is updated once for everyone.
3. **Mock upstream artifacts** (e.g. a `GraphArtifacts`) using `tests/conftest.py`
   fixtures until the real producer lands - you don't have to wait for Member 1.
4. **Write your property test** in `tests/properties/` and remove the
   module-level `pytest.mark.skip` when your package is ready. The property each
   file must establish is named at the top of that file.
5. **Keep module import side-effect free** - no training/IO at import time
   (especially the dashboard; put work inside `main()`).
6. **Dashboard and demo read precomputed `artifacts/` only** - never train or
   score live in the dashboard, so the demo stays fast and won't crash on stage.

## Build order (who unblocks whom)

`bfp.contracts` is already implemented, so everyone can start coding against the
shared types and mock upstream artifacts (via `tests/conftest.py`) from day one.
That said, real end-to-end runs depend on this order:

1. **Member 1 (`bfp.data`) - do this first.** The graph, temporal splits, and
   `address_index` are the foundation every other package consumes. Freeze the
   `GraphArtifacts` / `SplitAssignment` / `AddressIndex` outputs early so the
   rest of the team can switch from mocks to real data.
2. **Member 6 (`bfp.eval`) and Member 2 (`bfp.synth`) - next, in parallel.** The
   detectors need the shared `Evaluator` (so all four are scored identically) and
   Member 2's augmented training data. Both depend only on Member 1.
3. **Members 3 & 4 (`bfp.detect`) - after 1, 2, 6.** Train the four detectors on
   identical splits, compare them, and export the **winning detector** behind the
   `DetectorInference` interface.
4. **Member 5 (`bfp.attribute`, `bfp.explain`) and Member 6 (`bfp.stream`,
   `bfp.dashboard`) - last.** These consume the winning detector and Member 1's
   `address_index`, so they land after the detector is chosen (they can develop
   against a mock detector in the meantime).

In short: **Member 1 is the critical blocker** - prioritise it. Members 2 and 6's
evaluator come next, then the detectors, then attribution/explainability/streaming
/dashboard. Use the `bfp.contracts` mocks so no one is idle while waiting.
