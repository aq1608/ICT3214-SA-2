"""Atomic JSON helpers shared by the live simulator / monitor / dashboard."""
from __future__ import annotations

import json
import os
import tempfile
from typing import Any

LIVE_DIR = os.environ.get("BFP_LIVE_DIR", os.path.join("artifacts", "live"))


def live_path(*parts: str, root: str | None = None) -> str:
    return os.path.join(root or LIVE_DIR, *parts)


def write_json(path: str, data: Any) -> None:
    """Write JSON atomically (temp file + replace) so readers never see half a file."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path) or ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2, sort_keys=True, default=str)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def read_json(path: str, default: Any = None) -> Any:
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return default
