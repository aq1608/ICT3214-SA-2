"""Download raw datasets and CTI feeds into data/raw/ (Member 1 / integrator).

    python scripts/fetch_data.py                 # feeds + try datasets
    python scripts/fetch_data.py --skip-datasets # feeds only
    python scripts/fetch_data.py --verify        # re-hash files, compare with MANIFEST.json

Datasets
  * Elliptic   - Kaggle ``ellipticco/elliptic-data-set`` via the ``kaggle`` CLI
                 (needs ~/.kaggle/kaggle.json). Unzipped into data/raw/elliptic/.
  * Elliptic++ - Google Drive folder (link in github.com/git-disl/EllipticPlusPlus) via
                 ``gdown --folder`` if installed; otherwise download manually into
                 data/raw/ellipticpp/ (keep the "Transactions Dataset" / "Actors Dataset" folders).
  * Elliptic2  - request form at https://www.elliptic.co/elliptic2 ; put the 5 CSVs in
                 data/raw/elliptic2/. (Manual - no public direct link.)
Feeds (written to data/raw/feeds/)
  * OFAC SDN (sdn.xml) + the extracted XBT list from 0xB10C/ofac-sanctioned-digital-currency-addresses
  * Ransomwhere export JSON (api.ransomwhe.re/export)
  * CryptoScamDB blacklist urls.yaml (github.com/CryptoScamDB/blacklist)

Every downloaded file is recorded in data/raw/MANIFEST.json (url, sha256, bytes, UTC
time). Feeds change over time, so the manifest is what pins a build: commit the
manifest (not the data) and ``--verify`` before reporting numbers. Raw data is
gitignored. No API keys are read from code - Kaggle uses its own config file.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import shutil
import subprocess
import sys
import urllib.request

FEEDS = {
    "sdn.xml": ["https://www.treasury.gov/ofac/downloads/sdn.xml",
                "https://sanctionslistservice.ofac.treas.gov/api/PublicationPreview/exports/SDN.XML"],
    "ofac_sanctioned_addresses_XBT.txt": [
        "https://raw.githubusercontent.com/0xB10C/ofac-sanctioned-digital-currency-addresses/"
        "lists/sanctioned_addresses_XBT.txt"],
    "ransomwhere_export.json": ["https://api.ransomwhe.re/export"],
    "cryptoscamdb_urls.yaml": [
        "https://raw.githubusercontent.com/CryptoScamDB/blacklist/master/data/urls.yaml"],
}
ELLIPTICPP_DRIVE = "https://drive.google.com/drive/folders/1MRPXz79Lu_JGLlJ21MDfML44dKN9R08l"


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _download(urls: list[str], dest: str, timeout: int = 60) -> str | None:
    for url in urls:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "bfp-fetch/0.1 (ICT3214)"})
            with urllib.request.urlopen(req, timeout=timeout) as r, open(dest + ".part", "wb") as f:
                shutil.copyfileobj(r, f)
            os.replace(dest + ".part", dest)
            return url
        except Exception as e:  # noqa: BLE001 - report and try the next mirror
            print(f"  ! {url}: {e}")
    if os.path.exists(dest + ".part"):
        os.remove(dest + ".part")
    return None


def _record(manifest: dict, root: str, path: str, url: str) -> None:
    manifest[os.path.relpath(path, root)] = {
        "url": url, "sha256": _sha256(path), "bytes": os.path.getsize(path),
        "fetched_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}


def fetch_feeds(root: str, manifest: dict) -> None:
    d = os.path.join(root, "feeds")
    os.makedirs(d, exist_ok=True)
    for name, urls in FEEDS.items():
        dest = os.path.join(d, name)
        print(f"[feed] {name}")
        url = _download(urls, dest)
        if url:
            _record(manifest, root, dest, url)
        else:
            print(f"  -> FAILED; download manually into {dest}")


def fetch_datasets(root: str, manifest: dict) -> None:
    e = os.path.join(root, "elliptic")
    if shutil.which("kaggle"):
        print("[dataset] Elliptic via kaggle CLI")
        os.makedirs(e, exist_ok=True)
        rc = subprocess.call(["kaggle", "datasets", "download", "-d", "ellipticco/elliptic-data-set",
                              "-p", e, "--unzip"])
        if rc == 0:
            for dp, _, fs in os.walk(e):
                for f in fs:
                    _record(manifest, root, os.path.join(dp, f), "kaggle:ellipticco/elliptic-data-set")
    else:
        print("[dataset] Elliptic: `pip install kaggle` + ~/.kaggle/kaggle.json, or download "
              "https://www.kaggle.com/datasets/ellipticco/elliptic-data-set into", e)
    p = os.path.join(root, "ellipticpp")
    if shutil.which("gdown"):
        print("[dataset] Elliptic++ via gdown")
        rc = subprocess.call(["gdown", "--folder", ELLIPTICPP_DRIVE, "-O", p])
        if rc == 0:
            for dp, _, fs in os.walk(p):
                for f in fs:
                    _record(manifest, root, os.path.join(dp, f), ELLIPTICPP_DRIVE)
    else:
        print(f"[dataset] Elliptic++: `pip install gdown`, or download {ELLIPTICPP_DRIVE} into {p}")
    print(f"[dataset] Elliptic2: request at https://www.elliptic.co/elliptic2 and unzip into "
          f"{os.path.join(root, 'elliptic2')}")


def verify(root: str) -> int:
    path = os.path.join(root, "MANIFEST.json")
    if not os.path.exists(path):
        print("no MANIFEST.json")
        return 1
    with open(path, encoding="utf-8") as f:
        manifest = json.load(f)
    bad = 0
    for rel, info in manifest.items():
        p = os.path.join(root, rel)
        ok = os.path.exists(p) and _sha256(p) == info["sha256"]
        bad += not ok
        print(("OK   " if ok else "DIFF ") + rel)
    return 1 if bad else 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch raw datasets and CTI feeds")
    parser.add_argument("--dest", default="data/raw")
    parser.add_argument("--skip-feeds", action="store_true")
    parser.add_argument("--skip-datasets", action="store_true")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.verify:
        return verify(args.dest)
    os.makedirs(args.dest, exist_ok=True)
    mpath = os.path.join(args.dest, "MANIFEST.json")
    manifest = {}
    if os.path.exists(mpath):
        with open(mpath, encoding="utf-8") as f:
            manifest = json.load(f)
    if not args.skip_feeds:
        fetch_feeds(args.dest, manifest)
    if not args.skip_datasets:
        fetch_datasets(args.dest, manifest)
    with open(mpath, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
    print(f"manifest: {mpath} ({len(manifest)} files)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
