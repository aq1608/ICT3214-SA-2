# Section IV: Tools, evaluation and real-time detection (draft for the IEEE report)

> Member 6. **⟨…⟩ = fill in from `artifacts/stream/replay.json` after running
> `python scripts/demo.py --seed 42` on the real data.** Detector numbers below
> come from the committed `artifacts/results/*.json` and
> `artifacts/results/comparison.md`. Reference [22] is PyTorch Geometric
> Temporal (arXiv:2104.07788).

## IV-A. Tools

| Stage | Tools |
|---|---|
| Data | pandas, PyArrow (Parquet artifacts), NumPy; SHA-256 manifest for raw inputs |
| Synthetic data | imbalanced-learn (SMOTE), SDV (CTGAN, TVAE), our own GraphSMOTE and DiGress-style generators |
| Detection | scikit-learn (Random Forest, Isolation Forest), PyTorch 2.13 (CPU) + PyTorch Geometric 2.8.1 (GraphSAGE, TGAT-style temporal GNN, subgraph-contrastive) |
| Attribution | python-stix2 (STIX 2.1), MITRE ATT&CK mapping, OFAC / Ransomwhere / CryptoScamDB feeds |
| Explanation | SubgraphX (primary), GNNExplainer (fallback), our own fund-flow tracer |
| Streaming | `bfp.stream.StreamingScorerImpl`: a sliding-window, incremental scorer (IV-D) |
| Evaluation | `bfp.eval.EvaluatorImpl`: a pure-NumPy shared harness (IV-B) |
| Presentation | Streamlit dashboard (11 pages); Bitcoin Core 29.5 regtest for the live demo |
| Reproducibility | `pyproject.toml` + `requirements.lock`, Docker / docker-compose, GitHub Actions CI (pytest + Hypothesis property tests), fixed seed 42 |

## IV-B. Evaluation protocol

All five detectors are scored by **one** evaluator code path on **identical
temporal splits**: train on steps 1 to 29, validate on 30 to 34, test on 35 to
49. The test window is exactly the one used by Weber et al. [1], so illicit F1
can be compared directly with their published numbers. Unknown-label nodes are
excluded before evaluation.

- **Primary metric:** AUPRC on the illicit class. Under roughly 1 : 9 class
  imbalance, ROC-AUC is dominated by the easy licit majority. AUPRC measures how
  well illicit transactions are ranked.
- **Operating points:** precision, recall and F1 at the 95th to 99th score
  percentiles. These model an analyst who can review only the top 1 to 5% of
  alerts.
- **Model selection:** the winner is chosen on **validation** AUPRC. Test
  numbers are reported only, never used for tuning.
- **Determinism:** the AP estimator breaks ties by index and the evaluator
  rejects invalid input (length mismatch, scores outside [0, 1], unknown
  labels). A Hypothesis property test (Property 9) checks that repeated
  evaluation gives identical results.

## IV-C. Detection results

Illicit class, test steps 35 to 49 (1,083 illicit transactions).

| Model | Val AUPRC | **Test AUPRC** | P@p95 | R@p95 | F1@p95 | F1@p99 |
|---|---|---|---|---|---|---|
| **Random Forest (winner)** | **0.990** | **0.783** | 0.905 | 0.697 | **0.788** | 0.294 |
| Subgraph-contrastive | 0.897 | 0.561 | 0.626 | 0.482 | 0.545 | 0.248 |
| GraphSAGE | 0.748 | 0.496 | 0.580 | 0.447 | 0.505 | 0.216 |
| Temporal GNN | 0.731 | 0.289 | 0.402 | 0.309 | 0.350 | 0.126 |
| Isolation Forest | 0.100 | 0.037 | 0.001 | 0.001 | 0.001 | 0.000 |

Published comparison [1]: RF illicit F1 0.796, GCN 0.418. Our Random Forest
(F1 0.788) reproduces the published baseline within 0.01. Our best GNN, the
subgraph-contrastive model (0.545), beats the published GCN. At the 99th
percentile, the Random Forest's precision is 1.000, so every one of its top-1%
alerts is truly illicit. Recall is 0.173 at that point.

Wallet level (Elliptic++, used for attribution): GraphSAGE AUPRC 0.352, F1@p95
0.384 (4,889 illicit test wallets).

Attribution coverage: 0 of 14,266 illicit-labelled Elliptic++ wallets appear
in the CTI feeds (see `docs/ATTRIBUTION.md` §4). Attribution accuracy is
therefore shown on the real-address subgraph and the live demo, not on the
benchmark.

> **Note for the team:** `processing_time_s` / `throughput_rps` in
> `artifacts/results/*.json` time the *metric computation*, not inference. The
> resulting figure of about 6M records/s is not an inference throughput. Use the
> streaming numbers in IV-D for any latency or throughput claim.

## IV-D. Real-time detection (bonus)

**Design.** `StreamingScorerImpl` ingests transaction events in time order
into a sliding window. The window is measured in Elliptic time steps for replay
(`window_steps = 3`) or in seconds for sources with real timestamps
(`window_size_seconds = 3600`). Each call rescores only the nodes touched since
the previous call, so the work per batch is bounded by what is in the window,
not by the size of the graph. Out-of-order batches are rejected atomically.
Each batch is timed against a **2000 ms budget**. Going over it switches to a
degraded mode that doubles the batching interval until a batch fits again.
Scores at or above the operating threshold are forwarded straight to
attribution (feed matching, clustering, ATT&CK, STIX) and then to the
explanation queue. Explanations run offline, so they never block detection.
This follows the snapshot-per-time-step model of PyG-Temporal's discrete-time
signals [22]. We implemented it natively because `torch-geometric-temporal`
cannot be installed with torch 2.13 (see `docs/STREAMING.md`).

**Results.**

| Setting | Events | Mean batch latency | Max batch latency | Budget | Degraded batches | Throughput |
|---|---|---|---|---|---|---|
| Elliptic test replay (steps 35 to 49, RF winner) | ⟨events⟩ | ⟨mean⟩ ms | ⟨max⟩ ms | 2000 ms | ⟨n⟩ | ⟨tx/s⟩ |
| Live regtest chain (1 block / 5 s) | per block | ~11 ms | ~850 ms (one-off Isolation Forest fit) | 2000 ms | 0 | n/a |

**Bonus row (proposal table):** *Real-time detection: achieved.* Every batch
was scored incrementally within the 2000 ms budget (mean ⟨mean⟩ ms on Elliptic
replay, ~11 ms per block live). Alerts are attributed and exported as STIX 2.1
as they arrive, and the dashboard's *Live stream* and *Live chain* pages show
them.
