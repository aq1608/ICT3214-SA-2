"""Train and benchmark the detectors on the real Elliptic data (Members 3 & 4).

Loads the committed artifacts (fingerprint d07a1eec...), trains each detector on
the train split via `compare_models`, picks the winner on validation AUPRC,
scores the Weber test window (steps 35-49) through the shared EvaluatorImpl, and
writes one JSON per model + comparison.md to artifacts/results/ and every
checkpoint + winner.pkl/winner.json to artifacts/checkpoints/.

Training data and protocol come from the ``detect:`` section of the config
(``train_graph`` / ``train_split`` / ``refit_train_val``); the command-line flags
override them.

Usage:
    python scripts/train_detect.py                 # all detectors, as configured
    python scripts/train_detect.py --models random_forest isolation_forest
    python scripts/train_detect.py --graph artifacts/synth/graphsmote/graph \
        --split artifacts/synth/graphsmote/splits   # train on another augmented set
    python scripts/train_detect.py --graph artifacts/graph --split artifacts/splits \
        --no-refit --results artifacts/results_real --checkpoints=   # real-data baseline
"""
from __future__ import annotations

import argparse
import os
import time

import numpy as np

from bfp.data import io as dio
from bfp.detect import (
    GatV2Detector,
    GcnDetector,
    GraphSageDetector,
    IsolationForestDetector,
    RandomForestDetector,
    SubgraphContrastiveDetector,
    TemporalGnnDetector,
    TunedRandomForestDetector,
    compare_models,
)
from bfp.detect.compare import training_setup
from bfp.detect.results import PUBLISHED_BENCHMARKS

#: Gradient clipping + plateau LR schedule for the strict-inductive GNNs
#: (Chia et al. 2026, GCN training): clip the gradient norm at 2.0 and halve the
#: learning rate after 10 epochs without a better validation AUPRC.
_TWEAKS = {"grad_clip": 2.0, "lr_schedule": True, "lr_patience": 10}
#: Sliding window + warm start (Chia et al. 2026): 5 train steps, the next step
#: as in-window validation, stride 1, the model carried across windows.
_ROLLING = {"window": 5, "window_epochs": 50, "window_patience": 10, "grad_clip": 2.0}

FACTORIES = {
    "random_forest": lambda: RandomForestDetector(),
    # trees/depth + recency weighting chosen on validation (bfp.detect.baseline.RF_GRID)
    "random_forest_tuned": lambda: TunedRandomForestDetector(),
    "isolation_forest": lambda: IsolationForestDetector(),
    "graphsage": lambda: GraphSageDetector(epochs=60),
    # Strict-inductive GNNs early-stop on validation AUPRC, so `epochs` is an
    # upper bound rather than a fixed budget.
    "temporal_gnn": lambda: TemporalGnnDetector(epochs=300, patience=30, **_TWEAKS),
    "subgraph_contrastive": lambda: SubgraphContrastiveDetector(epochs=300, patience=30,
                                                                **_TWEAKS),
    "gcn": lambda: GcnDetector(epochs=300, patience=30, **_TWEAKS),
    "gat": lambda: GatV2Detector(epochs=300, patience=30, **_TWEAKS),
    "gcn_rolling": lambda: GcnDetector(**_ROLLING),
    "gat_rolling": lambda: GatV2Detector(**_ROLLING),
}


def pos_weight(labels, train_ids):
    y = labels[train_ids]
    y = y[y != -1]
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    return (n_neg / n_pos) if n_pos else 1.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml",
                    help="reads detect.train_graph / train_split / refit_train_val")
    ap.add_argument("--graph", default=None, help="training graph (default: from config)")
    ap.add_argument("--split", default=None, help="training split (default: from config)")
    refit = ap.add_mutually_exclusive_group()
    refit.add_argument("--refit", dest="refit", action="store_true", default=None,
                       help="refit each model on train+val before the test")
    refit.add_argument("--no-refit", dest="refit", action="store_false",
                       help="test the models fitted on train only")
    ap.add_argument("--results", default="artifacts/results")
    ap.add_argument("--checkpoints", default="artifacts/checkpoints",
                    help="per-model .pkl + winner.pkl/winner.json ('' to skip)")
    ap.add_argument("--models", nargs="*", default=list(FACTORIES))
    args = ap.parse_args()

    setup = training_setup(args.config)
    if (args.graph is None) != (args.split is None):
        ap.error("pass --graph and --split together")
    if args.graph is None:
        graph_dir, split_dir, note = setup["graph"], setup["split"], setup["note"]
    else:
        graph_dir, split_dir = args.graph, args.split
        name = os.path.basename(os.path.dirname(os.path.normpath(graph_dir)))
        note = ("real data only" if os.path.normpath(graph_dir) == os.path.normpath("artifacts/graph")
                else f"{name}-augmented (real graph + synthetic illicit rows in train only; "
                     "val/test 100% real)")
    do_refit = setup["refit"] if args.refit is None else args.refit

    graph = dio.load_graph(graph_dir)
    split = dio.load_split(split_dir)
    print(f"graph: {graph_dir}  N={graph.num_nodes} F={graph.node_features.shape[1]} "
          f"E={graph.num_edges} fingerprint={dio.graph_fingerprint(graph)[:16]}")
    print(f"training data: {note};  refit on train+val before test: {do_refit}")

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
        refit=do_refit,
        training_note=note,
    )
    print(f"total {time.perf_counter() - t0:.1f}s; table: {args.results}/comparison.md")
    published = PUBLISHED_BENCHMARKS.get("elliptic", {})
    if "random_forest_f1" in published:
        print(f"published Weber RF illicit-F1 = {published['random_forest_f1']}  "
              f"(GCN {published.get('gcn_f1')})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
