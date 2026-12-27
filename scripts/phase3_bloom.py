"""How much does first-failure analysis explain in a real multi-node log? BLOOM 176B, 384 GPUs.

Input is the public log of the run (369 MB, no licence stated, so neither it nor excerpts are kept here):
  https://huggingface.co/bigscience/tr11-176B-logs/resolve/main/logs/main/main_log.txt
  python -I scripts/phase3_bloom.py /path/to/main_log.txt

Failure reports of torchelastic less than 10 minutes apart form one group. A rule then looks for an
error that can be a cause, and treats communication errors as consequences. There are no cause labels
in the log, so this measures COVERAGE, not accuracy. The classes were written after reading the kinds
of error in this same log, so coverage elsewhere will be lower. Output: analysis/phase3/bloom_*.csv.
"""
import csv
import hashlib
import re
import statistics
import sys
from datetime import datetime
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "analysis" / "phase3"
SHA256 = "908ce0dd3cd0c42efa525ebfd94d314861733567f6441c62b98e82bf1d644cf5"
GAP_S, LOOKBACK = 600, 3000
# First match wins. Specific causes come first. A segmentation fault often happens while a failed job
# shuts down, so it ranks below them (moved there after the first run). Communication errors come last.
RULES = [
    ("storage", r"No space left on device|PermissionError"),
    ("data loader killed", r"killed by signal: Bus error"),
    ("GPU or driver", r"unhandled cuda error|CUDA error|ECC error|Megatron requires CUDA"),
    ("checkpoint or layout mismatch", r"loading state_dict|DP world size|not found in the checkpoint"),
    ("software or configuration", r"ModuleNotFoundError|TypeError|FileNotFoundError|AttributeError|usage: pretrain|AssertionError|failed to listen on any"),
    ("process crash", r"Segmentation fault"),
    ("communication symptom only", r"NCCL error|ncclSystemError|Socket Timeout|Connection reset|ncclUniqueId"),
]
RULES = [(name, re.compile(p)) for name, p in RULES]


def classify(lines: list[str]) -> str:
    return next((name for name, p in RULES if any(p.search(x) for x in lines)), "no error text")


def failure_groups(lines: list[str]) -> list[dict]:
    when = re.compile(r"time\s+: (\d{4}-\d\d-\d\d_\d\d:\d\d:\d\d)")
    reports = []
    for i, x in enumerate(lines):
        if m := when.search(x):
            host = re.search(r"host\s+: (\S+)", "\n".join(lines[i:i + 4]))
            reports.append((datetime.strptime(m[1], "%Y-%m-%d_%H:%M:%S"), i, host and host[1]))
    groups, before = [], 0
    for r in sorted(reports):
        if groups and (r[0] - groups[-1][-1][0]).total_seconds() < GAP_S:
            groups[-1].append(r)
        else:
            groups.append([r])
    out = []
    for g in groups:
        first, last = min(r[1] for r in g), max(r[1] for r in g)
        text = lines[max(before, first - LOOKBACK):last + 60]
        out.append({"date": g[0][0].date().isoformat(), "processes": len(g), "hosts": len({r[2] for r in g} - {None}),
                    "class": classify(text)})
        before = last + 60
    return out


def slowdowns(rate: list[tuple[int, float]], short: int = 100, long: int = 500, drop: float = 0.03) -> list[tuple[int, int]]:
    """Iteration ranges where the median speed falls 3% below the median of the 500 iterations before the fall."""
    out, base, start = [], None, None
    for i in range(long + short, len(rate), 10):
        now = statistics.median(v for _, v in rate[i - short:i])
        if start is None:
            base = statistics.median(v for _, v in rate[i - long - short:i - short])
            if now < base * (1 - drop):
                start = rate[i - short][0]
        elif now >= base * (1 - drop):
            out.append((start, rate[i][0]))
            start = None
    return out + ([(start, rate[-1][0])] if start is not None else [])


def main() -> None:
    raw = Path(sys.argv[1]).read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA256:
        sys.exit("The log differs from the version we analysed.")
    lines = raw.decode(errors="replace").split("\n")
    groups = failure_groups(lines)
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "bloom_failure_groups.csv", "w", newline="") as f:
        w = csv.DictWriter(f, groups[0], lineterminator="\n")
        w.writeheader()
        w.writerows(groups)
    step = re.compile(r"iteration\s+(\d+)/.*global batch size:\s+(\d+).*TFLOPs: ([\d.]+)")
    rate = {int(m[1]): float(m[3]) for x in lines if "TFLOPs" in x and (m := step.search(x)) and m[2] == "2048"}
    slow = slowdowns([(k, v) for k, v in sorted(rate.items()) if k < 94767])  # then 48 nodes became 24
    with open(OUT / "bloom_slowdowns.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerows([("first_iteration", "last_iteration"), *slow])
    count: dict[str, list[int]] = {}
    for g in groups:
        c = count.setdefault(g["class"], [0, 0])
        c[0] += 1
        c[1] += g["hosts"] == 1
    print(f"{len(groups)} groups, {sum(g['hosts'] == 1 for g in groups)} on a single host")
    for k, v in sorted(count.items(), key=lambda x: -x[1][0]):
        print(f"{k:32} {v[0]:3}  single host {v[1]}")
    print("slowdowns", slow)


if __name__ == "__main__":
    main()
