"""Raw-data manifest helpers in scripts/fetch_data.py (no network)."""
from __future__ import annotations

import hashlib
import importlib.util
import os

_SPEC = importlib.util.spec_from_file_location(
    "fetch_data", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                               "scripts", "fetch_data.py"))
fetch_data = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(fetch_data)


def _write(path, text="x"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)


def test_manifest_lists_exactly_the_files_a_build_can_read(tmp_path):
    root = str(tmp_path)
    _write(os.path.join(root, "feeds", "sdn.xml"), "<sdnList/>")
    _write(os.path.join(root, "elliptic", "elliptic_txs_classes.csv"), "txId,class\n")
    _write(os.path.join(root, "ellipticpp", "wallets_features_classes_combined.csv"))
    _write(os.path.join(root, "ellipticpp", "txs_classes.csv.part"))
    _write(os.path.join(root, "MANIFEST.json"), "{}")
    # an old manifest: Windows-style key, plus an entry whose file is gone
    old = {"feeds\\sdn.xml": {"url": "https://example.org/sdn.xml", "sha256": "0" * 64},
           "ellipticpp\\gone.csv": {"url": "u", "sha256": "1" * 64}}

    manifest = fetch_data.normalise(old, root)
    assert list(manifest) == ["feeds/sdn.xml"]                 # forward slashes, stale entry dropped
    assert fetch_data.record_present(root, manifest) == 1       # only the hand-placed Kaggle file
    assert set(manifest) == {"feeds/sdn.xml", "elliptic/elliptic_txs_classes.csv"}
    kaggle = manifest["elliptic/elliptic_txs_classes.csv"]
    assert kaggle["url"].startswith("kaggle:") and kaggle["bytes"] == len("txId,class\n")
    assert kaggle["sha256"] == hashlib.sha256(b"txId,class\n").hexdigest()
    assert manifest["feeds/sdn.xml"]["url"] == "https://example.org/sdn.xml"   # kept as recorded
    assert fetch_data.record_present(root, manifest) == 0       # idempotent


def test_verify_accepts_old_windows_keys(tmp_path, capsys):
    import json

    root = str(tmp_path)
    _write(os.path.join(root, "feeds", "a.txt"), "hello")
    good = hashlib.sha256(b"hello").hexdigest()
    with open(os.path.join(root, "MANIFEST.json"), "w", encoding="utf-8") as fh:
        json.dump({"feeds\\a.txt": {"sha256": good}}, fh)
    assert fetch_data.verify(root) == 0
    with open(os.path.join(root, "MANIFEST.json"), "w", encoding="utf-8") as fh:
        json.dump({"feeds/a.txt": {"sha256": "f" * 64}}, fh)
    assert fetch_data.verify(root) == 1
    assert "DIFF feeds/a.txt" in capsys.readouterr().out
