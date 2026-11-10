# Member 4 hand-off: detectors for Members 5 & 6

Branch `member4` (based on `member-3+++`). Owner: Wong Carric.

## What changed

| File | Change |
|---|---|
| `bfp/detect/_inductive.py` | New shared base for the Member 4 GNNs. Trains on the **train-period subgraph only**, early-stops on validation AUPRC, tunes the threshold to the F1-best point on validation, and `score_graph` **runs the model on the graph it is given**. |
| `bfp/detect/temporal.py` | TGAT-style temporal GNN, now on the inductive base. |
| `bfp/detect/subgraph_contrastive.py` | Contrastive GraphSAGE, now on the inductive base. The docstring states honestly that it contrasts node embeddings (2-hop computation subgraphs), not full Bit-CHetG subgraphs. |
| `bfp/detect/wallet.py` | New `WalletGraphSageDetector`: inductive GraphSAGE on the Elliptic++ **wallet** graph. |
| `scripts/train_wallet_detector.py` | Trains it and writes `artifacts/scores_wallets.npy`, the checkpoint and the result JSON. |
| `bfp/detect/base.py` | `score_graph` for feature-based detectors (RF, Isolation Forest) now uses the given graph's features instead of the cached ones. |
| `tests/test_detect_member4.py`, `tests/properties/test_detect_properties.py` | Contract tests, plus Property 8 (score range and purity) with hypothesis. |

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

**Transaction models** (Elliptic, test steps 35-49, 1,083 illicit)

| Model | Test AUPRC | Old run (transductive) |
|---|---|---|
| temporal_gnn | **0.317** | 0.297 |
| subgraph_contrastive | **0.583** (best F1 0.580) | 0.526 |

Random Forest (0.719) is still the strongest transaction detector.

**End-to-end check with Member 5's code** (`origin/member5`, run in a separate worktree)

- `run_attribution.py --threshold 0.9756` runs cleanly. It flags 86,189 wallets in 20,814 clusters, 9 of them attributed, but only 2 flagged wallets hit the CTI feed, so coverage is 0.0023%. CTI coverage is the bottleneck, not the detector.
- GNNExplainer and SubgraphX both run on `score_graph` for flagged wallets. They return 4–6 node subgraphs with fidelity ≈ 0.48. In the current member5 code, SubgraphX returns the same subgraph as GNNExplainer (0.0 s), so it looks like it reuses that result rather than searching on its own. That's for Member 5 to check.

## Known caveats

- **Wallet look-ahead:** several Elliptic++ wallet features are lifetime aggregates over the full history (Member 1's data notes). Training only sees train-period wallets and the edges among them, but the features themselves carry some future information. State this in the report.
- **`compare.py`** still picks the winner on **test** AUPRC. It should use validation AUPRC. Not changed yet.
- **`GraphSageDetector` (Member 3)** still returns cached scores from `score_graph`, so it can't be explained or score a new graph until it gets the same fix.
