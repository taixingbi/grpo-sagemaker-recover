"""EDA of the StepFun InfiniteHBD-Trace. Outputs: analysis/stepfun/."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from common import ANALYSIS, BLUE, MAPPING, SF_RAW, barh, finish, load_stepfun, pair_faults, plt, save_json

OUT = ANALYSIS / "stepfun"
CLUSTER_NODES = 400  # from the dataset README; only 231 of them appear in the trace


def down_nodes(f: pd.DataFrame) -> pd.DataFrame:
    """Step function of distinct nodes down, with overlapping faults on one node merged."""
    steps = []
    for _, g in f.sort_values("start_day").groupby("node_id"):
        end = -np.inf
        for s, e in zip(g.start_day, g.end_day):
            s = max(s, end)
            if e > s:
                steps += [(s, 1), (e, -1)]
                end = e
    d = pd.DataFrame(steps, columns=["day", "delta"]).groupby("day").delta.sum().cumsum().rename("down").reset_index()
    d["width"] = d.day.shift(-1) - d.day
    return d.dropna()


def weighted_quantile(x: pd.Series, w: pd.Series, q: float) -> float:
    o = np.argsort(x.to_numpy())
    cw = np.cumsum(w.to_numpy()[o])
    return float(x.to_numpy()[o][np.searchsorted(cw, q * cw[-1])])


def duration_table(f: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    g = f.groupby(by).duration_h
    t = g.describe(percentiles=[0.25, 0.5, 0.75, 0.9]).drop(columns="std")
    t["total_node_h"] = g.sum()
    return t.astype({"count": int}).sort_values("count", ascending=False).round(2)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    ev = load_stepfun()
    f = pair_faults(ev)
    cat = pd.read_csv(MAPPING).query("dataset == 'stepfun'").set_index("source_label").category
    f["category"] = (f.Level + " / " + f.Class).map(cat)

    duration_table(f, ["Level", "Class"]).to_csv(OUT / "classes.csv")
    duration_table(f, ["Level", "Class", "Desc"]).to_csv(OUT / "descriptions.csv")
    c = duration_table(f, ["category"])
    c.insert(1, "share", (c["count"] / len(f)).round(4))
    c.to_csv(OUT / "categories.csv")

    published = json.loads((SF_RAW / "fault_statistics.json").read_text())
    pub = {(l, k, d): n for l, cs in published.items() for k, ds in cs.items() if k != "LevelTotal"
           for d, n in ds.items() if d != "ClassTotal"}
    ours = f.groupby(["Level", "Class", "Desc"]).size().to_dict()

    d = down_nodes(f)
    ratio = d.down / CLUSTER_NODES
    window = ev.event_time.max() - ev.event_time.min()
    s = f.sort_values(["node_id", "start_day"])
    gap = s.start_day - s.groupby("node_id").end_day.shift()
    same = s.Class.eq(s.groupby("node_id").Class.shift())
    per_node = f.groupby("node_id").size()
    unknown = f.Desc.eq("Unknown Error")
    save_json({
        "trace_events": len(ev), "faults": len(f), "unpaired": int(f.duration_h.isna().sum()),
        "missing_values": int(ev.isna().sum().sum()), "duplicate_rows": int(ev.duplicated().sum()),
        "matches_published_statistics": ours == pub,
        "first_day": ev.event_time.min(), "last_day": ev.event_time.max(), "window_days": window,
        "nodes_with_fault": f.node_id.nunique(), "cluster_nodes": CLUSTER_NODES,
        "nonpositive_durations": int((f.duration_h <= 0).sum()),
        "duration_h": f.duration_h.describe(percentiles=[0.1, 0.5, 0.9, 0.99]).round(2).to_dict(),
        "fault_ratio_time_weighted": {"mean": float(np.average(ratio, weights=d.width)),
                                      "p50": weighted_quantile(ratio, d.width, 0.5), "p99": weighted_quantile(ratio, d.width, 0.99)},
        "faults_per_node_day": len(f) / (CLUSTER_NODES * window), "node_mtbf_days": CLUSTER_NODES * window / len(f),
        "nodes_with_repeat_fault": int((per_node > 1).sum()), "max_faults_one_node": int(per_node.max()),
        "faults_within_7d_of_repair": int((gap <= 7).sum()), "of_which_same_class": int(((gap <= 7) & same).sum()),
        "faults_sharing_exact_start_time": int(f.start_day.duplicated(keep=False).sum()),
        "largest_simultaneous_start": int(f.groupby("start_day").size().max()),
        "faults_described_unknown": int(unknown.sum()), "share_described_unknown": float(unknown.mean()),
    }, OUT / "summary.json")

    lab = f.groupby(["Level", "Class"]).size().sort_values(ascending=False)
    lab.index = [f"{k} ({l.split()[0]})" for l, k in lab.index]
    barh(lab, "StepFun: node faults by published class", "Faults (of 584)", OUT / "faults_by_class.png")
    med = c[c["count"] >= 10]["50%"].sort_values(ascending=False)
    barh(med, "StepFun: median node downtime per category (categories with at least 10 faults)", "Hours from fault_start to fault_end",
         OUT / "median_downtime.png", fmt="{:,.1f}")
    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.step(d.day, ratio * 100, where="post", color=BLUE, linewidth=1.5)
    ax.set_ylim(bottom=0)
    finish(fig, ax, "StepFun: share of the 400 nodes that are down", "Day of trace", "Nodes down (%)", OUT / "fault_ratio.png")


if __name__ == "__main__":
    main()
