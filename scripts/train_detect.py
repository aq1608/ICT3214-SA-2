"""Train and benchmark the detectors on the real Elliptic data (Members 3 & 4).

Loads the committed artifacts (fingerprint d07a1eec...), trains each detector on
the train split, scores the Weber test window (steps 35-49), evaluates through
the shared EvaluatorImpl, and writes one JSON per model to artifacts/results/.

Usage:
    python scripts/train_detect.py                 # all detectors
    python scripts/train_detect.py --models random_forest isolation_forest
    python scripts/train_detect.py --graph artifacts/synth/graphsmote/graph \
        --split artifacts/synth/graphsmote/splits   # train on augmented data
"""
from __future__ import annotations

import argparse
import time

import numpy as np

from bfp.data import io as dio
from bfp.detect import (
    GraphSageDetector,
    IsolationForestDetector,
    RandomForestDetector,
    SubgraphContrastiveDetector,
    TemporalGnnDetector,
    save_result,
)
from bfp.detect.results import PUBLISHED_BENCHMARKS
from bfp.eval import EvaluatorImpl

FACTORIES = {
    "random_forest": lambda: RandomForestDetector(),
    "isolation_forest": lambda: IsolationForestDetector(),
    "graphsage": lambda: GraphSageDetector(epochs=60),
    # Member 4 GNNs are strict-inductive and early-stop on validation AUPRC,
    # so `epochs` is an upper bound rather than a fixed budget.
    "temporal_gnn": lambda: TemporalGnnDetector(epochs=300, patience=30),
    "subgraph_contrastive": lambda: SubgraphContrastiveDetector(epochs=300, patience=30),
}


def pos_weight(labels, train_ids):
    y = labels[train_ids]
    y = y[y != -1]
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    return (n_neg / n_pos) if n_pos else 1.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph", default="artifacts/graph")
    ap.add_argument("--split", default="artifacts/splits")
    ap.add_argument("--results", default="artifacts/results")
    ap.add_argument("--models", nargs="*", default=list(FACTORIES))
    args = ap.parse_args()

    graph = dio.load_graph(args.graph)
    split = dio.load_split(args.split)
    print(f"graph: N={graph.num_nodes} F={graph.node_features.shape[1]} "
          f"E={graph.num_edges} fingerprint={dio.graph_fingerprint(graph)[:16]}")

    test_ids = np.asarray(split.test_nodes, dtype=np.int64)
    y_true = graph.labels[test_ids].astype(np.int64)
    pw = pos_weight(graph.labels, np.asarray(split.train_nodes, dtype=np.int64))
    # class_weights indexed by label {0,1}: upweight the illicit class by pos_weight
    class_weights = np.array([1.0, pw], dtype=np.float32)
    print(f"pos_weight(illicit)={pw:.2f}  test illicit={int((y_true==1).sum())}/{y_true.size}")

    ev = EvaluatorImpl()
    published = PUBLISHED_BENCHMARKS.get("elliptic", {})
    rows = []
    for mid in args.models:
        det = FACTORIES[mid]()
        det.model_id = mid
        t0 = time.perf_counter()
        det.fit(graph, split, class_weights=class_weights)
        fit_s = time.perf_counter() - t0
        y_score = det.score(test_ids)
        res = ev.evaluate(y_true, y_score, model_id=mid)
        save_result(res, args.results, published=published)
        best_f1 = max(res.f1.values()) if res.f1 else 0.0
        rows.append((mid, res.auprc, best_f1, fit_s))
        print(f"  {mid:22s} AUPRC={res.auprc:.4f}  best-F1={best_f1:.4f}  fit={fit_s:.1f}s")

    print("\n=== summary (illicit class) ===")
    print(f"{'model':22s} {'AUPRC':>8s} {'best-F1':>8s}")
    for mid, auprc, f1, _ in sorted(rows, key=lambda r: -r[1]):
        print(f"{mid:22s} {auprc:8.4f} {f1:8.4f}")
    if "random_forest_f1" in published:
        print(f"\npublished Weber RF illicit-F1 = {published['random_forest_f1']}  "
              f"(GCN {published.get('gcn_f1')})")
    if rows:
        winner = max(rows, key=lambda r: r[1])
        print(f"winner by AUPRC: {winner[0]} ({winner[1]:.4f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())