# Hand-off: Members 3, 4 and 6 (detection, evaluation, streaming, dashboard)

The detection models, the shared evaluator, the streaming scorer and the dashboard
are implemented and tested against the real data from Members 1 and 2. This page
explains what changed, how to set it up, how to run each part, and what is left.

Pairs with `instructions-for artifacts.md` (the Members 1 & 2 data hand-off).

## What's new since the data hand-off

| Area | What was added | Owner |
|---|---|---|
| `bfp/eval/evaluator.py` | `EvaluatorImpl` - one shared metrics path: illicit AUPRC (primary) + precision/recall/F1 at the 95th-99th percentiles + timing | 6 |
| `bfp/detect/baseline.py` | `RandomForestDetector`, `IsolationForestDetector` (scikit-learn, class-weighted) | 3 |
| `bfp/detect/graphsage.py` | `GraphSageDetector` (static GNN, PyG) | 3 |
| `bfp/detect/temporal.py` | `TemporalGnnDetector` (TGAT-style time-attention, core PyG) | 4 |
| `bfp/detect/subgraph_contrastive.py` | `SubgraphContrastiveDetector` (GraphSAGE encoder + contrastive loss; SOTA target) | 4 |
| `bfp/detect/base.py` | `BaseDetector` - shared scoring contract (scores in [0,1], no graph mutation, unknown-id reject, save/load) | 3/4 |
| `bfp/detect/compare.py` | `compare_models` - trains all four, ranks by AUPRC, exports the winner | 4 |
| `bfp/detect/results.py` | persist/load each model's `EvaluationResult` as JSON; published-benchmark table | 3/4 |
| `bfp/stream/scorer.py` | `StreamingScorerImpl` - sliding-window scoring, out-of-order reject, latency budget, degraded mode | 6 |
| `bfp/dashboard/app.py` + `pages.py` | 7-page Streamlit dashboard (reads precomputed artifacts only) | 6 |
| `scripts/train_detect.py` | one command to train + benchmark the detectors on the real data | 3/4 |

## Setup

1. Use **Python 3.11 or 3.12** (not 3.13/3.14 - `torch-sparse` won't build there).
2. From the repo root (`ICT3214-SA-2\`), create a venv and install:
   ```bash
   py -3.12 -m venv .venv
   .venv\Scripts\activate
   pip install -e .[dev]            # core + pytest + hypothesis + scikit-learn
   pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cpu
   pip install torch-geometric==2.8.1   # for the GNNs (GraphSAGE / temporal / subgraph)
   ```
   The CPU torch + PyG 2.8.1 combo is the tested one (see `requirements.lock`).
3. Put the data in place: unzip the Members 1 & 2 drop into `artifacts\` so you have
   `artifacts\graph\`, `artifacts\splits\`, `artifacts\synth\`, etc. Check the
   fingerprint at the top of `artifacts\data_report.md` is `d07a1eec7eb8ae93`.

> Note: this machine's default `python` is a cut-down build without pip. Always run
> the project with `py -3.12` (or your venv's `python` after activating).

## How to run

### Train and benchmark the detectors (Members 3 & 4)

```bash
# all five detectors on the real graph; writes artifacts/results/*.json
py -3.12 scripts/train_detect.py

# just the fast classical baselines
py -3.12 scripts/train_detect.py --models random_forest isolation_forest

# train on an augmented set instead of raw real data
py -3.12 scripts/train_detect.py --graph artifacts/synth/graphsmote/graph \
    --split artifacts/synth/graphsmote/splits
```

This prints a per-model AUPRC / best-F1 table, compares against the published Weber
RF F1 (0.796), names the winner, and saves one JSON per model under
`artifacts/results/`.

### Current real-data results (illicit class, test steps 35-49)

| Model | AUPRC | best F1 |
|---|---|---|
| Random Forest | 0.719 | 0.719 |
| Subgraph-Contrastive | 0.526 | 0.553 |
| GraphSAGE | 0.495 | 0.505 |
| Temporal GNN | 0.297 | 0.339 |
| Isolation Forest | 0.037 | 0.001 |

The classical RF leads (expected on Elliptic). The GNNs are untuned at 60 epochs -
raising epochs / hidden size and adding the GraphSMOTE augmentation is the obvious
next lever for Member 4.

### Run the dashboard (Member 6)

```bash
pip install streamlit
streamlit run bfp/dashboard/app.py
```

It reads only what is already in `artifacts/` - it never trains or scores live.
Pages whose inputs don't exist yet (attribution / STIX / forensic report from
Member 5) show a clear "stage unavailable" message instead of erroring.

### Use the pieces from your own code

```python
import numpy as np
from bfp.data import io as dio          # scripts only; inside bfp.* import from bfp.contracts
from bfp.detect import RandomForestDetector, compare_models
from bfp.eval import EvaluatorImpl

graph = dio.load_graph("artifacts/graph")
split = dio.load_split("artifacts/splits")

det = RandomForestDetector()
det.fit(graph, split, class_weights=np.array([1.0, 8.19]))   # pos_weight from the hand-off
scores = det.score(split.test_nodes)                          # P(illicit) in [0,1]
result = EvaluatorImpl().evaluate(graph.labels[split.test_nodes].astype(int), scores)
print(result.auprc)

winner = compare_models(graph, split)   # trains all four, returns the best detector
```

## Tests

```bash
py -3.12 -m pytest -q -m "not slow"
```
Current state: **104 passed, 3 skipped** (the 3 skips are Member 5's attribution /
explainability placeholders), plus 2 SDV-gated slow tests. The property tests cover
9 of the 11 correctness properties; the last two land with Member 5.

## Important conventions (unchanged from the data hand-off)

- **Labels:** `1` illicit, `0` licit, `-1` unknown. Keep `-1` out of training and
  scoring - the evaluator rejects it.
- **`pos_weight`:** 8.19 on real data; recompute (~3.0) for SMOTE/GraphSMOTE splits.
- **Scores:** every detector returns P(illicit) in `[0, 1]`, one per input node, and
  never mutates the graph.
- **Imports:** inside `bfp.*` packages, import only from `bfp.contracts`. Scripts may
  use `bfp.data.io` and the model classes directly.

## Deviations worth knowing

- **Temporal GNN and Subgraph-Contrastive use core PyG only.** The library
  `torch-geometric-temporal` pins `torch-sparse`, which won't install on the
  project's torch 2.13. Both models still satisfy the same interface and can be
  swapped for the library TGN in a torch ~2.1-2.3 environment later.
- **GNN detectors are transductive:** they train on, and cache a full-graph forward
  pass over, the graph passed to `fit`. `score()` is then a deterministic lookup, so
  scoring is fast and reproducible but a model must be refit to score a new graph.

## What's left

- **Member 5** - `bfp.attribute` + `bfp.explain` (feed matching, actor clustering,
  MITRE ATT&CK, STIX 2.1, SubgraphX/GNNExplainer, fund-flow, forensic report). Heads
  up from the data hand-off: only 11 of 12,807 feed addresses appear in Elliptic++
  and none are labelled illicit, so the real-address fallback in `artifacts/wallets/`
  is needed for the attribution demo.
- **Integration** - end-to-end `bfp/pipeline.py`, the one-command `scripts/demo.py`,
  the user manual, a clean-machine Docker run, and CI.

Full status lives in the spec `tasks.md` (Implementation status section).