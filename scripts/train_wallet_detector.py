"""Train the wallet-level detector and export wallet scores for Member 5.

Trains `WalletGraphSageDetector` strict-inductively on the Elliptic++ wallet
graph (fingerprint 76675f92...), evaluates it on the test wallets (steps 35-49)
through the shared EvaluatorImpl, and writes:

    artifacts/scores_wallets.npy                    P(illicit) per wallet node (N,)
    artifacts/checkpoints/wallet_graphsage.pkl      detector for the explainers
    artifacts/results_wallets/wallet_graphsage.json EvaluationResult (kept apart from
                                                    artifacts/results/, which the
                                                    dashboard ranks as transaction models)

Member 5 then runs:
    python scripts/run_attribution.py --scores artifacts/scores_wallets.npy \
        --threshold <printed threshold> --reports 20

Usage:
    python scripts/train_wallet_detector.py
    python scripts/train_wallet_detector.py --epochs 300 --hidden 128
"""
from __future__ import annotations

import argparse
import os
import time

import numpy as np

from bfp.data import io as dio
from bfp.detect import WalletGraphSageDetector, save_result
from bfp.eval import EvaluatorImpl


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph", default="artifacts/wallets/graph")
    ap.add_argument("--split", default="artifacts/wallets/splits")
    ap.add_argument("--scores", default="artifacts/scores_wallets.npy")
    ap.add_argument("--checkpoint", default="artifacts/checkpoints/wallet_graphsage.pkl")
    ap.add_argument("--results", default="artifacts/results_wallets")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--patience", type=int, default=30)
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    graph = dio.load_graph(args.graph)
    split = dio.load_split(args.split)
    print(f"wallet graph: N={graph.num_nodes:,} F={graph.node_features.shape[1]} "
          f"E={graph.num_edges:,} fingerprint={dio.graph_fingerprint(graph)[:16]}")

    det = WalletGraphSageDetector(hidden_dim=args.hidden, epochs=args.epochs,
                                  patience=args.patience, eval_every=args.eval_every,
                                  seed=args.seed, verbose=True)
    t0 = time.perf_counter()
    det.fit(graph, split)
    fit_s = time.perf_counter() - t0

    test_ids = np.asarray(split.test_nodes, dtype=np.int64)
    test_ids = test_ids[graph.labels[test_ids] != -1]
    y_true = graph.labels[test_ids].astype(np.int64)
    res = EvaluatorImpl().evaluate(y_true, det.score(test_ids), model_id=det.model_id)
    save_result(res, args.results)

    scores = det.score(range(graph.num_nodes))
    os.makedirs(os.path.dirname(os.path.abspath(args.scores)), exist_ok=True)
    np.save(args.scores, scores.astype(np.float64))
    det.save(args.checkpoint)

    flagged = int((scores >= det.threshold).sum())
    test_pred = det.score(test_ids) >= det.threshold
    tp = int((test_pred & (y_true == 1)).sum())
    prec = tp / max(int(test_pred.sum()), 1)
    rec = tp / max(int((y_true == 1).sum()), 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-12)
    print(f"\nfit {fit_s:.0f}s  best epoch {det.best_epoch_}  val AUPRC {det.val_auprc_:.4f}")
    print(f"test AUPRC {res.auprc:.4f}  |  at threshold {det.threshold:.4f}: "
          f"precision {prec:.4f} recall {rec:.4f} F1 {f1:.4f}")
    print(f"flagged wallets (all {graph.num_nodes:,}): {flagged:,}")
    print(f"wrote {args.scores}, {args.checkpoint}")
    print(f"\nMember 5: python scripts/run_attribution.py --scores {args.scores} "
          f"--threshold {det.threshold:.4f} --reports 20")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
