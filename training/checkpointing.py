"""Checkpoint integrity: a hash manifest written last, so a partial copy is detectable.

Standard library only. This file runs both inside the training container and locally.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path

MANIFEST = "integrity.json"
# SageMaker adds and removes these marker files next to ours while it uploads.
_MARKER = re.compile(r"\.sagemaker-upload(ing|ed)$")
_STEP = re.compile(r"^checkpoint-(\d+)$")


def is_marker(name: str) -> bool:
    return bool(_MARKER.search(name))


def sha256(path: Path) -> str:
    with open(path, "rb") as h:
        return hashlib.file_digest(h, "sha256").hexdigest()


def write_manifest(directory: Path, **extra) -> dict:
    """Hash every file in `directory` and write the manifest atomically, as the final file."""
    directory = Path(directory)
    files = {
        str(p.relative_to(directory)): {"size": p.stat().st_size, "sha256": sha256(p)}
        for p in sorted(directory.rglob("*"))
        if p.name != MANIFEST and not is_marker(p.name) and p.is_file()
    }
    manifest = {**extra, "files": files}
    tmp = directory / f".{MANIFEST}.tmp"
    tmp.write_text(json.dumps(manifest, indent=1))
    os.replace(tmp, directory / MANIFEST)
    return manifest


def verify(directory: Path) -> list[str]:
    """Return a list of problems. An empty list means the directory matches its manifest."""
    directory = Path(directory)
    try:
        files = json.loads((directory / MANIFEST).read_text())["files"]
    except FileNotFoundError:
        return ["manifest missing (incomplete save or upload)"]
    except (ValueError, KeyError, TypeError) as e:
        return [f"manifest unreadable: {type(e).__name__}"]
    files = {rel: meta for rel, meta in files.items() if not is_marker(rel)}
    if not files:
        return ["manifest lists no files"]
    problems = []
    for rel, meta in files.items():
        p = directory / rel
        if not p.is_file():
            problems.append(f"missing: {rel}")
        elif p.stat().st_size != meta["size"]:
            problems.append(f"size mismatch: {rel}")
        elif sha256(p) != meta["sha256"]:
            problems.append(f"hash mismatch: {rel}")
    return problems


def list_checkpoints(root: Path) -> list[tuple[int, Path]]:
    """Checkpoints under `root`, newest step first."""
    root = Path(root)
    if not root.is_dir():
        return []
    found = [(int(m[1]), p) for p in root.iterdir() if p.is_dir() and (m := _STEP.match(p.name))]
    return sorted(found, reverse=True)


def latest_valid(root: Path) -> tuple[Path | None, dict[str, list[str]]]:
    """Newest checkpoint that verifies, plus the problems of every newer one that was rejected."""
    rejected: dict[str, list[str]] = {}
    for _, path in list_checkpoints(root):
        problems = verify(path)
        if not problems:
            return path, rejected
        rejected[path.name] = problems
    return None, rejected
