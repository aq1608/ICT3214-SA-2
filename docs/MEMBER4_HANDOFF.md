# Member 4 hand-off: detectors for Members 5 & 6

Branch `member4` (based on `member-3+++`). Owner: Wong Carric.

## What changed

| File | Change |
|---|---|
| `bfp/detect/_inductive.py` | New shared base for the Member 4 GNNs. Trains on the **train-period subgraph only**, early-stops on validation AUPRC, tunes the threshold to the F1-best point on validation, and `score_graph` **runs the model on the graph it is given**. |
| `bfp/detect/temporal.py` | TGAT-style temporal GNN, now on the inductive base, trained with **focal loss** (README spec). |
| `bfp/detect/subgraph_contrastive.py` | Contrastive GraphSAGE, now on the inductive base, trained with **focal loss**. The docstring states honestly that it contrasts node embeddings (2-hop computation subgraphs), not full Bit-CHetG subgraphs. |
| `bfp/detect/wallet.py` | New `WalletGraphSageDetector`: inductive GraphSAGE on the Elliptic++ **wallet** graph. |
| `scripts/train_wallet_detector.py` | Trains it and writes `artifacts/scores_wallets.npy`, the checkpoint, and the result JSON to `artifacts/results_wallets/` (kept out of `artifacts/results/`, which the dashboard ranks as transaction models). |
| `bfp/detect/compare.py` | `compare_models` now picks the winner on **validation** AUPRC (test is only reported), saves every model to `artifacts/checkpoints/<model>.pkl`, the winner to `winner.pkl` + `winner.json`, and the table to `artifacts/results/comparison.md`. `load_winner()` loads it back. |
| `bfp/detect/results.py` | `save_result(..., extra=)` so each JSON also records `val_auprc` and the threshold. |
| `scripts/train_detect.py` | Now runs through `compare_models`, so it writes checkpoints and the winner as well. |
| `bfp/detect/base.py` | `score_graph` for feature-based detectors (RF, Isolation Forest) now uses the given graph's features instead of the cached ones. |
| `tests/test_detect_member4.py`, `tests/test_compare_member4.py`, `tests/properties/test_detect_properties.py` | Contract tests, focal loss, validation-based selection, plus Property 8 (score range and purity) with hypothesis. |

## For Member 6 (dashboard, stream, demo)

```bash
python scripts/train_detect.py      # all 5 detectors -> artifacts/results/*.json, comparison.md, checkpoints, winner
```

```python
from bfp.detect import load_winner
det = load_winner("artifacts/checkpoints")   # the transaction-level winner (DetectorInference)
```

Run it with **all** models: `--models` with a subset picks the winner among that subset only.

## Getting the Member 4 outputs

The Member 4 outputs are small (about 16 MB in total), so they are committed on the `member4` branch, force-added past `.gitignore`. Pulling the branch gives you them in `artifacts\`. You still need the Members 1 & 2 data zip for the graphs themselves (`instructions-for artifacts.md`).

| File | What it is | Who needs it |
|---|---|---|
| `scores_wallets.npy` | P(illicit) for all 822,942 Elliptic++ wallets | Member 5 |
| `checkpoints\wallet_graphsage.pkl` | Trained wallet model, for the explainers | Member 5 |
| `checkpoints\temporal_gnn.pkl`, `subgraph_contrastive.pkl` | Trained Member 4 transaction models | Members 4, 6 |
| `checkpoints\winner.json` | Which transaction model won (Random Forest) and its scores | Member 6 |
| `results\*.json`, `results\comparison.md` | Per-model metrics and the comparison table | Member 6 (dashboard), report |
| `results_wallets\wallet_graphsage.json` | Wallet model metrics | Report |

Not committed, because they are over GitHub's 100 MB limit: `random_forest.pkl`, `isolation_forest.pkl`, `graphsage.pkl` and `winner.pkl`. To get them, run `python scripts/train_detect.py` (about 4 minutes on CPU). `load_winner()` needs `winner.pkl`.

## For Member 5 (attribution + explainers)

```bash
python scripts/train_wallet_detector.py          # ~minutes on CPU
python scripts/run_attribution.py --scores artifacts/scores_wallets.npy \
    --threshold <threshold printed by the training script> --reports 20
```

```python
from bfp.detect import WalletGraphSageDetector
det = WalletGraphSageDetector.load("artifacts/checkpoints/wallet_graphsage.pkl")
det.threshold                     # operating threshold (F1-best on validation)
det.score([0, 1, 2])              # P(illicit) for wallet node ids
det.score_graph(masked_graph)     # runs the model on any GraphArtifacts (explainers)
```

- `score_graph` is pure message passing with no BatchNorm, so disjoint components are scored independently. Your batched disjoint-union masking (`batch_size=64`) is safe; there's a test for it.
- The threshold is **not 0.5**. Pass `--threshold` with the printed value, or read `det.threshold`.

## Results

All numbers are on the held-out test window. Training never sees test-period nodes or edges.

**Wallet model** (Elliptic++ wallets, 822,942 nodes, CPU fit 161 s)

| Metric | Value |
|---|---|
| best epoch / val AUPRC | 40 / 0.684 |
| test AUPRC | **0.352** |
| threshold (F1-best on val) | 0.9756 |
| test precision / recall / F1 at that threshold | 0.315 / 0.500 / 0.386 |
| wallets flagged (all 822,942) | 86,200 |

The big drop from validation to test suggests temporal drift. Validation AUPRC was also noisy between epochs (0.48 to 0.68).

**Transaction models** (Elliptic, test steps 35-49, 1,083 illicit; `python scripts/train_detect.py`, 237 s on CPU). Full table: `artifacts/results/comparison.md`.

| Model | Val AUPRC | Test AUPRC | Test best-F1 |
|---|---|---|---|
| random_forest **(winner, chosen on val)** | 0.990 | **0.783** | 0.788 |
| subgraph_contrastive (focal) | 0.897 | 0.561 | 0.545 |
| graphsage | 0.748 | 0.496 | 0.505 |
| temporal_gnn (focal) | 0.731 | 0.289 | 0.350 |
| isolation_forest | 0.100 | 0.037 | 0.001 |

- Random Forest wins on validation and on test. Its test F1 (0.788) is close to Weber et al.'s published RF (0.796).
- Focal loss (the spec) scored slightly lower than weighted cross-entropy did for both Member 4 models: contrastive 0.583 → 0.561, temporal 0.317 → 0.289. Cross-entropy is still available with `loss="ce"` for an ablation in the report.

**End-to-end check with Member 5's code** (`origin/member5`, run in a separate worktree)

- `run_attribution.py --threshold 0.9756` runs cleanly. It flags 86,189 wallets in 20,814 clusters, 9 of them attributed, but only 2 flagged wallets hit the CTI feed, so coverage is 0.0023%. CTI coverage is the bottleneck, not the detector.
- GNNExplainer and SubgraphX both run on `score_graph` for flagged wallets. They return 4–6 node subgraphs with fidelity ≈ 0.48. In the current member5 code, SubgraphX returns the same subgraph as GNNExplainer (0.0 s), so it looks like it reuses that result rather than searching on its own. That's for Member 5 to check.

## Known caveats

- **Wallet look-ahead:** several Elliptic++ wallet features are lifetime aggregates over the full history (Member 1's data notes). Training only sees train-period wallets and the edges among them, but the features themselves carry some future information. State this in the report.
- **Two different "winners".** `winner.pkl` is the best **transaction** detector (Elliptic). Member 5 attributes **wallets**, so they use `wallet_graphsage.pkl`, not the transaction winner.
- **`GraphSageDetector` (Member 3)** still returns cached scores from `score_graph`, so it can't be explained or score a new graph until it gets the same fix.
