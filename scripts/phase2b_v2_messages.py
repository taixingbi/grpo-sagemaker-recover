"""Build recovery_env/v2_messages.json: real error texts and log lines for simulator v2, each with its source.

    python scripts/phase2b_v2_messages.py   reads the private SageMaker records and runs the training script on CPU (under a minute)

Sources: "measured" = copied from a SageMaker job of this project; "local" = the same script and faults on CPU with a tiny model.
Edits: frames of our fault wrapper are removed, library paths get the container's prefix, account IDs are hidden.
"""
from __future__ import annotations

import json
import re
import shutil
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import local_faults as lf  # noqa: E402
from monitoring.aws import redact  # noqa: E402

LIBS = "/usr/local/lib/python3.12/site-packages/"
LOCAL = {"checkpoint_incompatible": "size_mismatch", "data_invalid_json": "invalid_json", "data_null_prompt": "null_prompt", "data_null_completion": "null_completion", "checkpoint_nan_weights": "nonfinite"}


def clean(trace: str) -> str:
    """Drop the wrapper's frames and use the paths of the container."""
    head, *frames = re.split(r'(?m)^(?=  File ")', trace)
    main = [i for i, f in enumerate(frames) if re.search(r"/train(_main)?\.py", f) and "sys.exit(main())" in f]
    out = head + "".join(frames[main[0]:] if main else frames)
    out = re.sub(r'"[^"]*/training/train\.py"', '"/opt/ml/input/data/code/train.py"', out.replace("train_main.py", "train.py"))
    out = re.sub(r'"[^"]*/site-packages/', f'"{LIBS}', out)
    out = re.sub(r'"[^"]*/(lib/python3\.12/)(?!site-packages)', r'"/usr/local/\1', out)
    return redact(out).rstrip()


def split(trace: str) -> dict:
    """The log shows the frames and the final error as two entries."""
    frames, last = re.split(r"\n(?=[\w.]+(?:Error|Exception)\b)", trace)[0], re.split(r"\n(?=[\w.]+(?:Error|Exception)\b)", trace)[-1]
    return {"trace": frames, "error": last}


def measured() -> dict:
    out = {}
    records = [(f, a["evidence"]) for f in sorted((ROOT / "experiments/phase2a/episodes").glob("*.json")) for a in (lambda x: x if isinstance(x, list) else x.values())(json.loads(f.read_text())["attempts"]) if a.get("evidence")]
    records += [(f, json.loads(f.read_text())["evidence"]) for f in sorted((ROOT / "experiments/phase2b/runs").glob("P*-1.json"))]
    for f, e in records:
        logs = [x["message"] for x in e["logs"]]
        for i, m in enumerate(logs):
            key = next((k for k, w in {"gpu_memory": "OutOfMemoryError", "checkpoint": "CheckpointError", "worker_killed": "DataLoader worker"}.items() if i and w in m and '"event"' not in m and "Traceback" in logs[i - 1]), None)
            if key and key not in out:
                out[key] = {"trace": clean(logs[i - 1] + "\n"), "error": redact(m.strip()), "source": "measured", "job": "phase2b P1" if "phase2b" in str(f) else "phase2a"}
        if "progress" not in out and any("Tokenizing train" in m for m in logs):
            out["progress"] = {"lines": [m for m in logs if "examples/s]" in m], "source": "measured", "job": "phase2a"}
        reason = (e.get("failure") or {}).get("failure_reason") or ""
        if reason.startswith("ClientError"):
            out["memory_reason"] = {"text": reason, "source": "measured", "job": "phase2b P1 and P2, two of two"}
        if reason == "AlgorithmError: , exit code: 137":
            out["kill_reason"] = {"text": reason, "source": "measured", "job": "phase2a F02, five of five"}
    return out


def local() -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp).resolve()
        template = work / "template"
        lf.make_model(template / "input/data/model")
        shutil.copytree(lf.CHANNELS / "train", template / "input/data/train")
        (template / "input/config").mkdir()
        lf.execute("control", {}, template, None, work)
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(lambda n: lf.execute(n, lf.CASES[n], template, work / "control", work), LOCAL))
        out = {}
        for name, key in LOCAL.items():
            text = (work / name / "stderr").read_text()
            last = text[text.rindex("Traceback (most recent call last)"):]
            out[key] = split(clean(last)) | {"source": "local"}
            if key == "size_mismatch":  # the tiny model's sizes do not belong to the real models
                out[key]["error"] = "RuntimeError: {message}"
        return out


def main() -> None:
    out = measured() | local()
    bad = [k for k, v in out.items() if str(ROOT) in json.dumps(v) or re.search(r"/Users/|/private/|run\.py", json.dumps(v))]
    if bad:
        sys.exit(f"private paths in {bad}")
    (ROOT / "recovery_env/v2_messages.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    for k, v in out.items():
        print(k, v["source"], len(v.get("trace", "")), "checkpoint" in v.get("trace", "").lower(), (v.get("error") or v.get("text") or "")[:110])


if __name__ == "__main__":
    main()
