"""Shared paths, loaders and plotting helpers."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "datasets" / "raw"
BD_RAW = RAW / "bytedance_alert_trace"
SF_RAW = RAW / "stepfun_infinitehbd"
ANALYSIS = ROOT / "analysis"
MAPPING = ANALYSIS / "category_mapping.csv"

BLUE, INK, MUTED, GRID = "#257de0", "#191919", "#666666", "#e6e6e6"


def load_bytedance() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return (jobs, node_labels, events). `events` keeps exact duplicate rows."""
    jobs = pd.read_parquet(BD_RAW / "data" / "jobs.parquet")
    events = pd.read_parquet(BD_RAW / "data" / "events.parquet")
    nodes = pd.DataFrame(
        [(j, ip, s) for j, raw in zip(jobs.job_id, jobs.ip_status) for ip, s in json.loads(raw).items()],
        columns=["job_id", "ip", "status"],
    )
    nodes["faulty"] = nodes.status.eq("faulty")
    for c in ("start_time", "end_time"):
        jobs[c] = pd.to_datetime(jobs[c])
    events["event_time"] = pd.to_datetime(events.event_time)
    return jobs.drop(columns="ip_status"), nodes, events


def load_stepfun() -> pd.DataFrame:
    """Return the raw StepFun start/end event list as a flat frame."""
    df = pd.json_normalize(json.loads((SF_RAW / "fault_trace.json").read_text()))
    return df.rename(columns=lambda c: c.replace("fault_type.", ""))


def pair_faults(events: pd.DataFrame) -> pd.DataFrame:
    """Match each fault_start to the next fault_end of the same node and fault type (FIFO)."""
    key = ["node_id", "Level", "Class", "Desc"]
    parts = []
    for kind, col in (("fault_start", "start_day"), ("fault_end", "end_day")):
        p = events[events.event_type.eq(kind)].copy()
        p["k"] = p.groupby(key).cumcount()
        parts.append(p.rename(columns={"event_time": col})[key + ["k", col]])
    f = parts[0].merge(parts[1], on=key + ["k"], how="outer", validate="1:1").drop(columns="k")
    f["duration_h"] = (f.end_day - f.start_day) * 24
    return f.sort_values(["start_day", "node_id"]).reset_index(drop=True)


def save_json(obj: dict, path: Path) -> None:
    path.write_text(json.dumps(obj, indent=2, default=float) + "\n")


def barh(values: pd.Series, title: str, xlabel: str, path: Path, fmt: str = "{:,.0f}") -> None:
    """Single-series horizontal bar chart, largest on top, value at each tip."""
    v = values.iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 1.3 + 0.32 * len(v)))
    ax.barh(v.index.astype(str), v.values, height=0.6, color=BLUE)
    for y, x in enumerate(v.values):
        ax.annotate(fmt.format(x), (x, y), xytext=(4, 0), textcoords="offset points", va="center", fontsize=8, color=INK)
    ax.margins(x=0.1)
    finish(fig, ax, title, xlabel, "", path, grid="x")


def finish(fig, ax, title: str, xlabel: str, ylabel: str, path: Path, grid: str = "y") -> None:
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    ax.set_xlabel(xlabel, color=MUTED)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.grid(axis=grid, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=MUTED, length=0, labelsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)
