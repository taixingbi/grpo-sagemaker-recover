"""Download the two public datasets at pinned revisions and verify their SHA-256.

Raw files go to datasets/raw/ (git-ignored). Provenance goes to datasets/manifest.json.
Usage: python scripts/download_data.py
"""
from __future__ import annotations

import hashlib
import json
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "datasets" / "raw"
MANIFEST = ROOT / "datasets" / "manifest.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    manifest = json.loads(MANIFEST.read_text())
    for name, ds in manifest["datasets"].items():
        for rel, expected in ds["files"].items():
            dest = RAW / name / rel
            if not (dest.exists() and sha256(dest) == expected):
                dest.parent.mkdir(parents=True, exist_ok=True)
                url = ds["base_url"].format(revision=ds["revision"]) + rel
                print(f"downloading {url}")
                with urllib.request.urlopen(url, timeout=120) as r:
                    dest.write_bytes(r.read())
            actual = sha256(dest)
            if actual != expected:
                raise SystemExit(f"checksum mismatch: {dest}\n expected {expected}\n actual   {actual}")
            print(f"ok  {name}/{rel}")


if __name__ == "__main__":
    main()
