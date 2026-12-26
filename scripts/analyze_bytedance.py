"""EDA of the ByteDance llm-training-alert-trace. Outputs: analysis/bytedance/."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control, fisher_exact, hypergeom

from common import ANALYSIS, BLUE, MAPPING, barh, finish, load_bytedance, plt, save_json

OUT = ANALYSIS / "bytedance"


def within_job_enrichment(flag: pd.Series, nodes: pd.DataFrame) -> dict:
    """Do faulty nodes carry `flag` more often than chance, holding each job's flag rate fixed?

    Null: inside each job, faulty labels fall on nodes at random. The total overlap is then a
    sum of independent hypergeometrics, whose exact distribution is obtained by convolution.
    """
    g = pd.DataFrame({"job": nodes.job_id, "x": flag, "f": nodes.faulty, "both": flag & nodes.faulty})
    g = g.groupby("job").agg(n=("x", "size"), x=("x", "sum"), f=("f", "sum"), both=("both", "sum"))
    dist = np.array([1.0])
    for r in g.itertuples():
        dist = np.convolve(dist, hypergeom(r.n, r.x, r.f).pmf(np.arange(r.f + 1)))
    obs, exp = int(g.both.sum()), float((g.f * g.x / g.n).sum())
    return {"observed": obs, "expected": exp, "ratio": obs / exp if exp else np.nan,
            "p_greater": float(min(1.0, dist[obs:].sum()))}


def hit_at_k(nodes: pd.DataFrame, score: pd.Series, k: int) -> tuple[int, float]:
    """Jobs where a faulty node is in the top-k by score, and the count expected at random."""
    # Shuffle first so that ties are broken without using file order.
    d = nodes.assign(score=score).sample(frac=1, random_state=0).sort_values("score", ascending=False, kind="stable")
    hits = int(d.groupby("job_id").head(k).groupby("job_id").faulty.any().sum())
    g = nodes.groupby("job_id").faulty.agg(["size", "sum"])
    rand = float((1 - hypergeom(g["size"], g["sum"], k).pmf(0)).sum())
    return hits, rand


def independent_jobs(sets: pd.Series, threshold: float) -> list[str]:
    """Greedily keep jobs whose node set has Jaccard < threshold with every job already kept."""
    kept: list[str] = []
    for job in sets.index:
        if all(len(sets[job] & sets[k]) / len(sets[job] | sets[k]) < threshold for k in kept):
            kept.append(job)
    return kept


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    jobs, nodes, raw = load_bytedance()
    ev = raw.drop_duplicates()
    cat = pd.read_csv(MAPPING).query("dataset == 'bytedance'").set_index("source_label")

    # --- jobs ---
    jobs["duration_h"] = (jobs.end_time - jobs.start_time).dt.total_seconds() / 3600
    alerts = ev.groupby(["job_id", "ip"]).size().rename("alerts")
    nodes = nodes.merge(alerts, how="left", left_on=["job_id", "ip"], right_index=True).fillna({"alerts": 0})
    nodes["alerting"] = nodes.alerts > 0
    j = jobs.merge(nodes.groupby("job_id").agg(
        nodes=("ip", "size"), faulty_nodes=("faulty", "sum"), alerting_nodes=("alerting", "sum"),
        faulty_alerting=("faulty", lambda f: int((f & nodes.loc[f.index, "alerting"]).sum()))), on="job_id")
    j = j.merge(raw.groupby("job_id").size().rename("raw_events"), on="job_id")
    j = j.merge(ev.groupby("job_id").size().rename("unique_events"), on="job_id")
    last = ev.groupby("job_id").event_time.max()
    j["last_alert_to_end_min"] = (j.end_time - j.job_id.map(last)).dt.total_seconds() / 60
    j["alerting_share"] = j.alerting_nodes / j.nodes
    j.drop(columns=["start_time", "end_time"]).to_csv(OUT / "jobs.csv", index=False)
    j[["duration_h", "nodes", "faulty_nodes", "alerting_share", "raw_events", "unique_events",
       "last_alert_to_end_min"]].describe().T.round(3).to_csv(OUT / "job_summary.csv")

    # --- event types: incidence is per (job, node), so repeated rows do not inflate it ---
    pairs = ev.drop_duplicates(["job_id", "ip", "event"]).merge(nodes[["job_id", "ip", "faulty"]], on=["job_id", "ip"])
    t = pd.DataFrame({
        "category": cat.category, "raw_rows": raw.groupby("event").size(), "unique_rows": ev.groupby("event").size(),
        "jobs": pairs.groupby("event").job_id.nunique(), "job_nodes": pairs.groupby("event").size(),
        "faulty_job_nodes": pairs.groupby("event").faulty.sum()})
    idx = pd.MultiIndex.from_frame(nodes[["job_id", "ip"]])

    def enrich(groups) -> pd.DataFrame:
        rows = {}
        for name, d in groups:
            flag = pd.Series(idx.isin(pd.MultiIndex.from_frame(d[["job_id", "ip"]])), index=nodes.index)
            rows[name] = within_job_enrichment(flag, nodes)
        r = pd.DataFrame(rows).T
        r["q_bh"] = false_discovery_control(r.p_greater)
        return r

    t = t.join(enrich(pairs.groupby("event"))[["expected", "ratio", "p_greater", "q_bh"]])
    t.sort_values("jobs", ascending=False).rename_axis("event").round(5).to_csv(OUT / "event_types.csv")

    pc = pairs.assign(category=pairs.event.map(cat.category))
    c = pc.groupby("category").agg(event_types=("event", "nunique"), jobs=("job_id", "nunique"))
    dedup = pc.drop_duplicates(["job_id", "ip", "category"])
    c["job_nodes"] = dedup.groupby("category").size()
    c["faulty_job_nodes"] = dedup.groupby("category").faulty.sum()
    c = c.join(enrich(dedup.groupby("category"))[["expected", "ratio", "p_greater", "q_bh"]])
    c = c.sort_values("jobs", ascending=False)
    c.round(5).to_csv(OUT / "categories.csv")

    # --- alerts versus faulty labels ---
    ct = pd.crosstab(nodes.faulty, nodes.alerting)
    ct.to_csv(OUT / "faulty_vs_alerting.csv")
    odds, p = fisher_exact(ct)
    kinds = pairs.groupby(["job_id", "ip"]).event.nunique()
    n_kinds = pd.Series(idx.map(kinds), index=nodes.index).fillna(0)
    loc = pd.DataFrame([{"ranking": name, "k": k, "jobs_hit": h, "random_expected": r}
                        for name, s in (("alert count", nodes.alerts), ("distinct alert types", n_kinds))
                        for k in (1, 3, 5, 10) for h, r in [hit_at_k(nodes, s, k)]])
    loc.round(3).to_csv(OUT / "naive_localization.csv", index=False)

    # --- independence between jobs ---
    sets = nodes.groupby("job_id").ip.agg(set)
    pj = [len(a & b) / len(a | b) for i, a in enumerate(sets) for b in sets.iloc[i + 1:]]
    robust = []
    for thr in (0.5, 0.9):
        keep = nodes.job_id.isin(independent_jobs(sets, thr))
        sub = nodes[keep]
        flags = {"any alert": nodes.alerting}
        for name, d in dedup.groupby("category"):
            flags[name] = pd.Series(idx.isin(pd.MultiIndex.from_frame(d[["job_id", "ip"]])), index=nodes.index)
        for name, flag in flags.items():
            robust.append({"max_jaccard": thr, "jobs_kept": sub.job_id.nunique(), "faulty_labels": int(sub.faulty.sum()),
                           "flag": name, **within_job_enrichment(flag[keep], sub)})
    pd.DataFrame(robust).round(5).to_csv(OUT / "enrichment_robustness.csv", index=False)
    rec = nodes.groupby("ip").agg(jobs=("job_id", "nunique"), faulty=("faulty", "sum"))

    save_json({
        "jobs": len(jobs), "gpu_generation": jobs.gpu_generation.value_counts().to_dict(),
        "event_rows": len(raw), "unique_event_rows": len(ev), "exact_duplicate_share": 1 - len(ev) / len(raw),
        "event_types": raw.event.nunique(), "missing_values": int(raw.isna().sum().sum() + jobs.isna().sum().sum()),
        "events_outside_job_window": int(((m := ev.merge(jobs, on="job_id")).event_time.lt(m.start_time) | m.event_time.gt(m.end_time)).sum()),
        "job_node_labels": len(nodes), "distinct_nodes": nodes.ip.nunique(), "faulty_labels": int(nodes.faulty.sum()),
        "distinct_faulty_nodes": int((rec.faulty > 0).sum()), "nodes_faulty_in_multiple_jobs": int((rec.faulty > 1).sum()),
        "nodes_in_multiple_jobs": int((rec.jobs > 1).sum()),
        "job_pairs": len(pj), "job_pairs_jaccard_ge_0.9": int(np.sum(np.array(pj) >= 0.9)),
        "job_pairs_jaccard_ge_0.5": int(np.sum(np.array(pj) >= 0.5)),
        "faulty_nodes_with_alert": int(ct.loc[True, True]), "faulty_nodes_silent": int(ct.loc[True, False]),
        "jobs_with_any_faulty_alerting": int((j.faulty_alerting > 0).sum()),
        "pooled_fisher": {"odds_ratio": odds, "p_two_sided": p},
        "within_job_any_alert": within_job_enrichment(nodes.alerting, nodes),
    }, OUT / "summary.json")

    top = t.sort_values(["jobs", "job_nodes"], ascending=False).head(20).jobs
    barh(top, "ByteDance: 20 most widespread alert types", "Jobs with at least one alert (of 98)", OUT / "alert_types_by_jobs.png")
    barh(c.jobs, "ByteDance: jobs affected per alert category (our grouping, not in the dataset)",
         "Jobs with at least one alert (of 98)", OUT / "categories_by_jobs.png")
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.hist(j.alerting_share, bins=np.linspace(0, 1, 21), color=BLUE, edgecolor="white", linewidth=1.5)
    finish(fig, ax, "ByteDance: share of a job's nodes that raised any alert", "Alerting nodes / all nodes in job", "Jobs", OUT / "alerting_share.png")


if __name__ == "__main__":
    main()
