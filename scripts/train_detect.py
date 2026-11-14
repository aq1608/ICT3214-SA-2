"""Train and benchmark the detectors on the real Elliptic data (Members 3 & 4).

Loads the committed artifacts (fingerprint d07a1eec...), trains each detector on
the train split via `compare_models`, picks the winner on validation AUPRC,
scores the Weber test window (steps 35-49) through the shared EvaluatorImpl, and
writes one JSON per model + comparison.md to artifacts/results/ and every
checkpoint + winner.pkl/winner.json to artifacts/checkpoints/.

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
    compare_models,
)
from bfp.detect.results import PUBLISHED_BENCHMARKS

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
    ap.add_argument("--checkpoints", default="artifacts/checkpoints",
                    help="per-model .pkl + winner.pkl/winner.json ('' to skip)")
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

    t0 = time.perf_counter()
    # One shared path: identical split, shared evaluator, winner picked on
    # VALIDATION AUPRC, every checkpoint + winner.pkl written.
    compare_models(
        graph, split,
        detectors={mid: FACTORIES[mid]() for mid in args.models},
        class_weights=class_weights,
        results_dir=args.results or None,
        checkpoints_dir=args.checkpoints or None,
    )
    print(f"total {time.perf_counter() - t0:.1f}s; table: {args.results}/comparison.md")
    published = PUBLISHED_BENCHMARKS.get("elliptic", {})
    if "random_forest_f1" in published:
        print(f"published Weber RF illicit-F1 = {published['random_forest_f1']}  "
              f"(GCN {published.get('gcn_f1')})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
