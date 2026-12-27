"""Conventional fault localization on the ByteDance trace, and the limit set by the data.

Every method ranks the nodes of one job; a hit means that a node labelled `faulty` is in the top k.
Ties are resolved exactly, as the expected value over random tie-breaking. The method list was fixed
before the first run and every method is reported. No method sees node identity across jobs, except
the one named "leak check". CPU only. Output: analysis/phase3/localization.{csv,json}.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import hypergeom

from common import ANALYSIS, MAPPING, load_bytedance, save_json

OUT = ANALYSIS / "phase3"
KS = (1, 5, 10)
CAUSE_LIKE = ["gpu_hardware", "host_hardware", "network", "host_os", "storage", "gpu_runtime", "software_process"]
SYMPTOM_LIKE = ["distributed_communication"]


def hit(score: np.ndarray, faulty: np.ndarray, k: int) -> float:
    """Probability that the top k holds a faulty node when ties are broken at random."""
    k = min(k, len(score))
    cut = np.sort(score)[::-1][k - 1]
    above, tied = score > cut, score == cut
    if (above & faulty).any():
        return 1.0
    return float(1 - hypergeom(tied.sum(), (tied & faulty).sum(), k - above.sum()).pmf(0))


def job_groups(sets: pd.Series, threshold: float) -> pd.Series:
    """Label connected groups of jobs that share at least `threshold` of their nodes (Jaccard)."""
    label = {j: i for i, j in enumerate(sets.index)}
    for a in sets.index:
        for b in sets.index:
            if a < b and len(sets[a] & sets[b]) / len(sets[a] | sets[b]) >= threshold and label[a] != label[b]:
                old, new = label[b], label[a]
                label = {j: new if v == old else v for j, v in label.items()}
    return pd.Series(label)


def node_table() -> tuple[pd.DataFrame, list[str]]:
    jobs, nodes, raw = load_bytedance()
    ev = raw.drop_duplicates().merge(jobs[["job_id", "start_time", "end_time"]], on="job_id")
    ev["cat"] = ev.event.map(pd.read_csv(MAPPING).query("dataset == 'bytedance'").set_index("source_label").category)
    key = ["job_id", "ip"]
    size = nodes.groupby("job_id").size()
    kinds = ev.drop_duplicates(key + ["event"])
    # Rarity: an alert that few nodes of the same job raise says more about the node that raised it.
    spread = kinds.groupby(["job_id", "event"]).ip.nunique()
    share = pd.Series(spread.values / size.reindex(spread.index.get_level_values(0)).values, spread.index)
    kinds = kinds.assign(rarity=-np.log(share.reindex(pd.MultiIndex.from_frame(kinds[["job_id", "event"]])).values))
    left = (ev.end_time - ev.event_time).dt.total_seconds()
    start = (ev.event_time - ev.start_time).dt.total_seconds()
    f = pd.DataFrame({
        "count": ev.groupby(key).size(), "kinds": kinds.groupby(key).size(), "rarity": kinds.groupby(key).rarity.sum(),
        "first": start.groupby([ev.job_id, ev.ip]).min(), "last_to_end": left.groupby([ev.job_id, ev.ip]).min()})
    for name, cats in (("cause", CAUSE_LIKE), ("symptom", SYMPTOM_LIKE)):
        d = ev[ev.cat.isin(cats)]
        f[f"first_{name}"] = (d.event_time - d.start_time).dt.total_seconds().groupby([d.job_id, d.ip]).min()
        f[f"kinds_{name}"] = d.drop_duplicates(key + ["event"]).groupby(key).size()
    cats = sorted(ev.cat.unique())
    for c in cats:
        f[f"has_{c}"] = ev[ev.cat.eq(c)].groupby(key).size().gt(0)
    n = nodes.merge(f, how="left", left_on=key, right_index=True).reset_index(drop=True)
    n["alerting"] = n["count"].notna()
    return n, cats


def conditional_logit(x: np.ndarray, y: np.ndarray, job: np.ndarray, l2: float = 1.0) -> np.ndarray:
    """Weights that make faulty nodes likely among the nodes of their own job."""
    _, j = np.unique(job, return_inverse=True)
    n_faulty = np.bincount(j, y)

    def loss(w):
        s = x @ w
        top = np.full(j.max() + 1, -np.inf)
        np.maximum.at(top, j, s)
        e = np.exp(s - top[j])
        z = np.bincount(j, e)
        grad = x.T @ (y - n_faulty[j] * e / z[j])
        return -(s @ y - n_faulty @ (np.log(z) + top)) + l2 * w @ w / 2, -grad + l2 * w

    return minimize(loss, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B").x


def learned_scores(n: pd.DataFrame, cats: list[str], groups: pd.Series) -> np.ndarray:
    """Leave-one-job-group-out scores, so near-copies of a job never help to predict it."""
    g = n.groupby("job_id")
    x = n[[f"has_{c}" for c in cats]].fillna(False).astype(float)
    x["silent"] = ~n.alerting
    x["silent_share"] = x.silent * g.alerting.transform("mean")
    x["log_count"] = np.log1p(n["count"].fillna(0))
    x["rarity"] = n.rarity.fillna(0)
    x["first_rank"] = g["first"].rank(pct=True, ascending=False).fillna(0)
    x["last_rank"] = g["last_to_end"].rank(pct=True, ascending=False).fillna(0)
    x = x.astype(float).to_numpy()
    y, job, grp = n.faulty.to_numpy(float), n.job_id.to_numpy(), n.job_id.map(groups).to_numpy()
    out = np.zeros(len(n))
    for held in np.unique(grp):
        tr, te = grp != held, grp == held
        mu, sd = x[tr].mean(0), x[tr].std(0) + 1e-9
        out[te] = ((x[te] - mu) / sd) @ conditional_logit((x[tr] - mu) / sd, y[tr], job[tr])
    return out


def methods(n: pd.DataFrame, cats: list[str], groups: pd.Series) -> dict[str, np.ndarray]:
    g = n.groupby("job_id")
    share = g.alerting.transform("mean")
    comm = n["has_distributed_communication"].fillna(False).astype(bool)
    comm_share = comm.groupby(n.job_id).transform("mean")
    # Decision tree: a cause-like alert beats everything, earliest first. Without one, if most nodes
    # complain about their peers, suspect those that do not. Otherwise use the first alert.
    first_cause, first = -n.first_cause, -n["first"]
    has_cause = g.first_cause.transform("count") > 0
    tree = np.where(has_cause, first_cause.fillna(-np.inf), np.where(comm_share > 0.5, ~comm, first.fillna(-np.inf)))
    other = n.groupby("ip").faulty.transform("sum") - n.faulty
    return {
        "random": np.zeros(len(n)),
        "alert count": n["count"].fillna(0).to_numpy(),
        "distinct alert types": n.kinds.fillna(0).to_numpy(),
        "first alert": first.fillna(-np.inf).to_numpy(),
        "last alert before the end": (-n.last_to_end).fillna(-np.inf).to_numpy(),
        "first cause-like alert": first_cause.fillna(-np.inf).to_numpy(),
        "rare alerts within the job": n.rarity.fillna(0).to_numpy(),
        "silent node when most nodes alert": np.where(share > 0.5, ~n.alerting, n.kinds.fillna(0)).astype(float),
        "decision tree": tree.astype(float),
        "learned ranking, held-out job groups": learned_scores(n, cats, groups),
        "leak check: labelled faulty in another job": other.to_numpy(float),
    }


def ceiling(n: pd.DataFrame, k: int) -> pd.Series:
    """Best expected top-k hit per job for ANY method that has only this job's alerts.

    A node without alerts has an empty record, so nothing distinguishes it from the other silent
    nodes. An oracle can name an alerting faulty node, or guess k times among the silent ones.
    """
    def one(d):
        silent = d[~d.alerting]
        if (d.faulty & d.alerting).any():
            return 1.0
        return float(1 - hypergeom(len(silent), silent.faulty.sum(), min(k, len(silent))).pmf(0))
    return n.groupby("job_id")[["alerting", "faulty"]].apply(one).sort_index()


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    n, cats = node_table()
    groups = job_groups(n.groupby("job_id").ip.agg(set), 0.5)
    codes, grp = np.unique(groups.sort_index().to_numpy(), return_inverse=True)
    rng = np.random.default_rng(0)
    draws = [np.bincount(rng.integers(0, len(codes), len(codes)), minlength=len(codes)) for _ in range(2000)]
    by_job = {j: d.index.to_numpy() for j, d in n.groupby("job_id")}
    y = n.faulty.to_numpy()

    def interval(v):
        num, den = np.bincount(grp, v), np.bincount(grp)
        return np.quantile([w @ num / (w @ den) for w in draws], [0.025, 0.975])

    rows = []
    for name, s in methods(n, cats, groups).items():
        for k in KS:
            v = np.array([hit(s[i], y[i], k) for _, i in sorted(by_job.items())])
            lo, hi = interval(v)
            rows.append({"method": name, "k": k, "expected_hits": v.sum(), "jobs": len(v), "share": v.mean(), "low": lo, "high": hi})
    for k in KS:
        v = ceiling(n, k).to_numpy()
        lo, hi = interval(v)
        rows.append({"method": "CEILING for any method", "k": k, "expected_hits": v.sum(), "jobs": len(v), "share": v.mean(), "low": lo, "high": hi})
    t = pd.DataFrame(rows)
    t.round(4).to_csv(OUT / "localization.csv", index=False)
    faulty_alerts = (n.faulty & n.alerting).groupby(n.job_id).any()
    save_json({"jobs": len(by_job), "job_groups_sharing_half_their_nodes": len(codes),
               "jobs_where_a_faulty_node_alerted": int(faulty_alerts.sum()),
               "faulty_nodes": int(y.sum()), "faulty_nodes_that_alerted": int((n.faulty & n.alerting).sum())},
              OUT / "localization.json")
    print(t.pivot(index="method", columns="k", values="expected_hits").round(1).to_string())
    print((OUT / "localization.json").read_text())


if __name__ == "__main__":
    main()
