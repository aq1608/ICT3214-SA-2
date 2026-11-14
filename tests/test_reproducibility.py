"""Golden-file reproducibility tests (Task 13.4, Requirements 1.10 / 12.3).

Two guarantees:

1. The committed graph artifacts reload to exactly the fingerprint recorded in
   their own `meta.json` - i.e. the on-disk graph is internally consistent and a
   reload is byte-identical to what was written (data reproducibility).
2. The seeded demo is deterministic: running `scripts/demo.py --seed 42` twice
   produces byte-identical `report.md` / `summary.json` / `stix.json`
   (pipeline reproducibility).

Both skip cleanly when the real artifacts are absent (teammates / CI without the
data drop), so the suite stays green everywhere; they assert hard when the data
IS present.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys

import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_GRAPH = os.path.join(_ROOT, "artifacts", "graph")
_REPORTS = os.path.join(_ROOT, "artifacts", "reports")


def _have_graph() -> bool:
    return os.path.exists(os.path.join(_GRAPH, "meta.json")) and \
        os.path.exists(os.path.join(_GRAPH, "node_features.npy"))


def _sha(path: str) -> str | None:
    if not os.path.exists(path):
        return None
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def test_committed_graph_matches_recorded_fingerprint():
    """Reloading the committed graph reproduces its own recorded fingerprint."""
    if not _have_graph():
        pytest.skip("real graph artifacts not present (run build_data.py / unzip the drop)")
    from bfp.data import io as dio

    meta = json.load(open(os.path.join(_GRAPH, "meta.json"), encoding="utf-8"))
    recorded = meta.get("fingerprint")
    assert recorded, "meta.json has no fingerprint"
    graph = dio.load_graph(_GRAPH)
    assert dio.graph_fingerprint(graph) == recorded  # byte-identical reload


@pytest.mark.slow
def test_demo_outputs_byte_identical_across_runs(tmp_path):
    """Two seeded demo runs produce byte-identical report / summary / stix.

    Outputs go to temporary folders (``--out``) so the test never overwrites the
    real ``artifacts/reports`` the dashboard shows."""
    if not _have_graph():
        pytest.skip("real graph artifacts not present")

    def run_once(out):
        subprocess.run(
            [sys.executable, "scripts/demo.py", "--seed", "42", "--max-reports", "10",
             "--out", str(out)],
            cwd=_ROOT, check=True, capture_output=True, text=True)
        return {f: _sha(os.path.join(str(out), "reports", f))
                for f in ("report.md", "summary.json", "stix.json")}

    before = {f: _sha(os.path.join(_REPORTS, f)) for f in ("report.md", "summary.json")}
    first = run_once(tmp_path / "run1")
    second = run_once(tmp_path / "run2")
    after = {f: _sha(os.path.join(_REPORTS, f)) for f in ("report.md", "summary.json")}
    assert before == after, "the test must not touch the real artifacts/reports"
    assert first == second, f"demo outputs differ across seeded runs: {first} vs {second}"
    assert first["summary.json"] is not None  # something was actually produced