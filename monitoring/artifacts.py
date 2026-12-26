"""Inspect checkpoints in S3 and verify model artifacts. Read-only on S3."""
from __future__ import annotations

import json
import re
import tarfile
from pathlib import Path
from urllib.parse import urlparse

from monitoring.aws import call
from training.checkpointing import MANIFEST, is_marker, verify

_CKPT = re.compile(r"^checkpoint-(\d+)/(.+)$")


def split_uri(uri: str) -> tuple[str, str]:
    u = urlparse(uri)
    if u.scheme != "s3" or not u.netloc:
        raise ValueError(f"not an S3 URI: {uri}")
    return u.netloc, u.path.lstrip("/")


def list_objects(s3, bucket: str, prefix: str):
    kwargs = {"Bucket": bucket, "Prefix": prefix}
    while True:
        r = call(s3, "list_objects_v2", **kwargs)
        yield from r.get("Contents", [])
        if not r.get("IsTruncated"):
            return
        kwargs["ContinuationToken"] = r["NextContinuationToken"]


def inspect_checkpoints(s3, uri: str) -> list[dict]:
    """Compare each checkpoint's S3 listing with its manifest: names and sizes, not hashes."""
    bucket, prefix = split_uri(uri.rstrip("/") + "/")
    found: dict[int, dict[str, int]] = {}
    for o in list_objects(s3, bucket, prefix):
        if (m := _CKPT.match(o["Key"][len(prefix):])) and not is_marker(o["Key"]):
            found.setdefault(int(m[1]), {})[m[2]] = o["Size"]
    report = []
    for step, objs in sorted(found.items(), reverse=True):
        problems = []
        if MANIFEST not in objs:
            problems.append("manifest missing (incomplete save or upload)")
        else:
            body = call(s3, "get_object", Bucket=bucket, Key=f"{prefix}checkpoint-{step}/{MANIFEST}")["Body"].read()
            try:
                expected = {f: m for f, m in json.loads(body)["files"].items() if not is_marker(f)}
            except (ValueError, KeyError):
                problems.append("manifest unreadable")
            else:
                problems += [f"missing: {f}" for f in expected if f not in objs]
                problems += [f"size mismatch: {f}" for f, m in expected.items() if f in objs and objs[f] != m["size"]]
        report.append({"step": step, "objects": len(objs), "bytes": sum(objs.values()), "problems": problems, "sizes_ok": not problems})
    return report


def verify_model(s3, uri: str, workdir: Path) -> dict:
    """Download model.tar.gz, extract it safely and check every file hash against its manifest."""
    bucket, key = split_uri(uri)
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    archive, target = workdir / "model.tar.gz", workdir / "model"
    with open(archive, "wb") as h:
        for chunk in call(s3, "get_object", Bucket=bucket, Key=key)["Body"].iter_chunks(1 << 20):
            h.write(chunk)
    with tarfile.open(archive) as t:
        t.extractall(target, filter="data")  # rejects absolute paths, traversal and special files
    problems = verify(target)
    meta = json.loads((target / MANIFEST).read_text()) if not problems else {}
    return {"ok": not problems, "problems": problems, "archive_bytes": archive.stat().st_size, "step": meta.get("step"), "eval_loss": meta.get("eval_loss")}
