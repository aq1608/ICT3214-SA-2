"""Persist and load detector EvaluationResults (Task 7.9).

Every detector's result is written as one JSON file under `artifacts/results/`
so the comparison table and report figures are regenerated from files, never
assembled by hand. Published-benchmark figures can be attached for the
AUPRC/F1-vs-SOTA comparison (Requirement 5.3).
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict

from bfp.contracts import EvaluationResult

__all__ = ["save_result", "load_result", "load_all_results", "PUBLISHED_BENCHMARKS"]

# Published illicit-class figures to compare against (Requirement 5.3).
# Weber et al. 2019 report illicit F1/precision/recall on the Elliptic test set
# (time steps 35-49); they do NOT report AUPRC, so F1 is the like-for-like metric.
PUBLISHED_BENCHMARKS = {
    "elliptic": {
        "random_forest_f1": 0.796,   # Weber et al. 2019, RF on AF features
        "gcn_f1": 0.418,             # Weber et al. 2019, GCN
        "source": "Weber et al. 2019 (arXiv:1908.02591), illicit-class F1 on test steps 35-49",
    },
}


def save_result(result: EvaluationResult, out_dir: str = "artifacts/results",
                published: dict | None = None, extra: dict | None = None) -> str:
    """Write one `<model_id>.json` under `out_dir`; return its path.

    ``extra`` adds fields to the JSON (e.g. ``val_auprc`` used for model
    selection) without touching the frozen ``EvaluationResult`` contract.
    """
    os.makedirs(out_dir, exist_ok=True)
    payload = asdict(result)
    # dict keys are floats (percentiles) -> JSON needs str keys
    for k in ("precision", "recall", "f1"):
        payload[k] = {str(kk): vv for kk, vv in payload[k].items()}
    if published is not None:
        payload["published"] = published
    if extra:
        payload.update(extra)
    path = os.path.join(out_dir, f"{result.model_id or 'model'}.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, sort_keys=True)
        fh.write("\n")
    return path


def load_result(path: str) -> dict:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def load_all_results(out_dir: str = "artifacts/results") -> dict[str, dict]:
    """Every `*.json` in `out_dir`, keyed by model id (filename stem)."""
    if not os.path.isdir(out_dir):
        return {}
    out = {}
    for f in sorted(os.listdir(out_dir)):
        if f.endswith(".json"):
            out[f[:-5]] = load_result(os.path.join(out_dir, f))
    return out