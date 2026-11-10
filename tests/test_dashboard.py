"""Headless unit tests for the dashboard data layer (Member 6).

Tests the pure artifact loaders and page registry without launching Streamlit
(Requirement 12.2 missing-stage logic is exercised via the loaders returning
None when an artifact is absent).
"""
from __future__ import annotations

import json
import os

from bfp.dashboard import pages
from bfp.dashboard.app import PAGES


def test_page_registry_complete():
    expected = {"Overview", "Model comparison", "Live stream", "Entity investigation",
                "Fund-flow / explanation", "Synthetic-data validation", "Downloads"}
    assert set(PAGES) == expected
    assert all(callable(fn) for fn in PAGES.values())


def test_load_results_reads_json(tmp_path):
    d = tmp_path / "results"
    d.mkdir()
    (d / "random_forest.json").write_text(json.dumps({"model_id": "random_forest", "auprc": 0.72}))
    (d / "graphsage.json").write_text(json.dumps({"model_id": "graphsage", "auprc": 0.80}))
    got = pages.load_results(str(d))
    assert set(got) == {"random_forest", "graphsage"}
    assert got["graphsage"]["auprc"] == 0.80


def test_loaders_return_none_when_missing(tmp_path):
    # missing artifacts -> None, which pages translate into a "stage unavailable" message
    assert pages._load_json(str(tmp_path / "nope.json")) is None
    assert pages.load_results(str(tmp_path / "no_results")) == {}