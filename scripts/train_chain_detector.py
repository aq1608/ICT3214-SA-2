"""Train the live-chain detector on labelled data the simulator generated.

The live monitor exports every session as a labelled dataset. This script
trains ``LearnedChainDetector`` (a Random Forest over behavioural features, no
CTI columns) on one such session and writes the model the monitor then uses to
score a *new* chain in real time:

    artifacts/checkpoints/chain_model.pkl        the model (loaded by the monitor)
    artifacts/results_live/chain_model.json      metrics, split, feature importances
    artifacts/results_live/training_snapshots.csv  the training data, kept for the record
                                                 (resetting the chain clears artifacts/live)

Input: ``artifacts/live/dataset_snapshots.csv`` - one row per (address, block)
with the features exactly as the monitor saw them when it scored that address,
plus the simulator's ground truth (role, campaign, illicit 0/1).

Evaluation is temporal and by campaign, like the batch pipeline:
campaigns are ordered by first block; the earliest ~60% train the model, the
next ~20% tune the threshold (best F1), the last ~20% are the test set. Rows are
assigned by block height, so no test block is ever seen in training. Reported:
snapshot-level AUPRC, and address-level precision / recall (an address counts as
flagged if any of its snapshots reaches the threshold), overall and per
laundering stage. The deployed model is then refitted on every row, keeping the
threshold tuned on validation.

Usage:
    python scripts/train_chain_detector.py
    python scripts/train_chain_detector.py --snapshots path/to/dataset_snapshots.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
from datetime import datetime, timezone

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bfp.chain.graph import FEATURES, NEIGHBOUR_FEATURES  # noqa: E402
from bfp.chain.learned import (  # noqa: E402
    DEFAULT_MODEL_PATH,
    MODEL_FEATURES,
    LearnedChainDetector,
    model_view,
)

MIN_CAMPAIGNS = 5


def load_snapshots(path: str) -> dict:
    """Read ``dataset_snapshots.csv`` into arrays (model view, labels, heights, ...)."""
    with open(path, encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise SystemExit(f"{path} is empty: let the live chain run for a while first")
    missing = [n for n in (*[f for f in FEATURES if f != "taint_hops"], *NEIGHBOUR_FEATURES)
               if n not in rows[0]]
    if missing:
        raise SystemExit(f"{path} has no column(s) {missing}: it was written by an older "
                         "monitor; restart the live stack and collect a new session")
    own = np.zeros((len(rows), len(FEATURES)))
    for j, name in enumerate(FEATURES):
        if name != "taint_hops":          # CTI column: not exported as a feature, never used
            own[:, j] = [float(r[name]) for r in rows]
    nbr = np.array([[float(r[n]) for n in NEIGHBOUR_FEATURES] for r in rows])
    return {"x": model_view(own, nbr),
            "y": np.array([int(r["illicit"]) for r in rows]),
            "height": np.array([int(r["height"]) for r in rows]),
            "address": np.array([r["address"] for r in rows], dtype=object),
            "role": np.array([r["role"] for r in rows], dtype=object),
            "campaign": np.array([r["campaign"] for r in rows], dtype=object)}


def campaign_starts(d: dict) -> list[tuple[str, int]]:
    """(campaign id, first block) for every campaign, oldest first."""
    starts: dict[str, int] = {}
    for c, h in zip(d["campaign"], d["height"]):
        if c:
            starts[c] = min(starts.get(c, h), h)
    return sorted(starts.items(), key=lambda kv: kv[1])


def stage(role: str) -> str:
    return "peel_hop" if role.startswith("peel_hop") else role


def address_metrics(d: dict, mask: np.ndarray, scores: np.ndarray, thr: float) -> dict:
    """Address-level precision / recall on the rows in ``mask`` (flagged = any snapshot)."""
    addr, y, role = d["address"][mask], d["y"][mask], d["role"][mask]
    flagged = {a for a, s in zip(addr, scores) if s >= thr}
    truth = {a: int(v) for a, v in zip(addr, y)}
    role_of = dict(zip(addr, role))
    illicit = {a for a, v in truth.items() if v == 1}
    tp, fp = len(flagged & illicit), len(flagged - illicit)
    by_stage: dict[str, dict] = {}
    for a in illicit:
        s = by_stage.setdefault(stage(role_of[a]), {"total": 0, "flagged": 0})
        s["total"] += 1
        s["flagged"] += int(a in flagged)
    prec = tp / (tp + fp) if tp + fp else None
    rec = tp / len(illicit) if illicit else None
    return {"addresses": len(truth), "illicit_addresses": len(illicit), "flagged": len(flagged),
            "true_positives": tp, "false_positives": fp,
            "precision": prec, "recall": rec,
            "f1": (2 * prec * rec / (prec + rec)) if prec and rec else 0.0,
            "false_positive_roles": sorted({role_of[a] for a in flagged - illicit}),
            "by_stage": dict(sorted(by_stage.items()))}


def tune_threshold(d: dict, mask: np.ndarray, scores: np.ndarray) -> float:
    """Address-level F1-best threshold on the validation rows (ties: the higher one)."""
    best_thr, best_f1 = 0.5, -1.0
    for thr in np.round(np.arange(0.05, 0.96, 0.01), 2):
        f1 = address_metrics(d, mask, scores, float(thr))["f1"]
        if f1 >= best_f1:
            best_thr, best_f1 = float(thr), f1
    return best_thr


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--snapshots", default="artifacts/live/dataset_snapshots.csv")
    ap.add_argument("--model", default=DEFAULT_MODEL_PATH)
    ap.add_argument("--results", default="artifacts/results_live")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--training-seed", default=os.environ.get("BFP_SEED", ""),
                    help="simulator seed of the session the snapshots came from (recorded only)")
    args = ap.parse_args()
    from sklearn.metrics import average_precision_score

    d = load_snapshots(args.snapshots)
    camps = campaign_starts(d)
    if len(camps) < MIN_CAMPAIGNS:
        raise SystemExit(f"only {len(camps)} campaign(s) in {args.snapshots}; need at least "
                         f"{MIN_CAMPAIGNS} to hold some out. Let the live chain run longer "
                         "(see docs/USER_MANUAL.md, 'Train the live-chain model').")
    n_test = max(1, round(0.2 * len(camps)))
    n_val = max(1, round(0.2 * len(camps)))
    n_train = len(camps) - n_val - n_test
    val_from, test_from = camps[n_train][1], camps[n_train + n_val][1]
    h = d["height"]
    train, val, test = h < val_from, (h >= val_from) & (h < test_from), h >= test_from
    print(f"snapshots: {len(h):,} rows, {len(set(d['address'])):,} addresses, "
          f"{len(camps)} campaigns (blocks {h.min()}-{h.max()})")
    print(f"split by block: train < {val_from} ({n_train} campaigns, {train.sum():,} rows) | "
          f"val {val_from}-{test_from - 1} ({n_val}, {val.sum():,}) | "
          f"test >= {test_from} ({n_test}, {test.sum():,})")

    det = LearnedChainDetector(seed=args.seed).fit(d["x"][train], d["y"][train])
    thr = tune_threshold(d, val, det.score_view(d["x"][val]))
    det.threshold = thr
    test_scores = det.score_view(d["x"][test])
    test_m = address_metrics(d, test, test_scores, thr)
    val_m = address_metrics(d, val, det.score_view(d["x"][val]), thr)
    auprc = float(average_precision_score(d["y"][test], test_scores))
    print(f"threshold {thr:.2f} (best address-level F1 on validation: {val_m['f1']:.3f})")
    print(f"TEST  snapshot AUPRC {auprc:.4f} | addresses: precision "
          f"{test_m['precision'] if test_m['precision'] is not None else float('nan'):.3f} "
          f"recall {test_m['recall'] if test_m['recall'] is not None else float('nan'):.3f} "
          f"({test_m['true_positives']}/{test_m['illicit_addresses']} illicit caught, "
          f"{test_m['false_positives']} false alarms)")
    for s, v in test_m["by_stage"].items():
        print(f"      {s:16s} {v['flagged']}/{v['total']}")
    importances = det.importances()

    # deploy: refit on every row, keep the validation-tuned threshold
    final = LearnedChainDetector(threshold=thr, seed=args.seed).fit(d["x"], d["y"])
    final.meta = {
        "trained": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": args.snapshots, "training_seed": args.training_seed or None,
        "train_rows": int(len(h)), "train_addresses": int(len(set(d["address"]))),
        "train_campaigns": len(camps), "test_campaigns": n_test,
        "test_auprc": round(auprc, 4), "test_precision": test_m["precision"],
        "test_recall": test_m["recall"], "threshold": thr,
    }
    path = final.save(args.model)

    os.makedirs(args.results, exist_ok=True)
    kept = os.path.join(args.results, "training_snapshots.csv")
    if os.path.abspath(kept) != os.path.abspath(args.snapshots):
        shutil.copyfile(args.snapshots, kept)
    report = {
        "model_id": final.model_id, "model": "RandomForestClassifier (300 trees, balanced)",
        "features": list(MODEL_FEATURES), "cti_features_used": [],
        "trained": final.meta["trained"], "training_seed": final.meta["training_seed"],
        "snapshots": int(len(h)), "addresses": int(len(set(d["address"]))),
        "illicit_snapshot_share": float(d["y"].mean()),
        "campaigns": len(camps),
        "split": {"rule": f"by block: train < {val_from}, val {val_from}-{test_from - 1}, "
                          f"test >= {test_from}",
                  "train": {"campaigns": n_train, "rows": int(train.sum())},
                  "val": {"campaigns": n_val, "rows": int(val.sum())},
                  "test": {"campaigns": n_test, "rows": int(test.sum())}},
        "threshold": thr, "threshold_selected_on": "validation address-level F1",
        "val": val_m, "test": {"snapshot_auprc": auprc, **test_m},
        "feature_importances": importances,
        "deployed": "refitted on all rows with the validation-tuned threshold",
    }
    with open(os.path.join(args.results, "chain_model.json"), "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
        fh.write("\n")
    print(f"wrote {path} and {os.path.join(args.results, 'chain_model.json')}")
    print("Restart the monitor (or reset the chain and start again) to score with it.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
