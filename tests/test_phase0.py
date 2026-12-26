"""Validation tests. Data-dependent tests skip when datasets/raw/ has not been downloaded."""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from analyze_bytedance import within_job_enrichment  # noqa: E402
from analyze_stepfun import down_nodes, weighted_quantile  # noqa: E402
from common import MAPPING, RAW, load_bytedance, load_stepfun, pair_faults  # noqa: E402

needs_data = pytest.mark.skipif(not RAW.exists(), reason="run scripts/download_data.py first")


@pytest.fixture(scope="session")
def bytedance():
    return load_bytedance()


@needs_data
def test_checksums():
    for name, ds in json.loads((ROOT / "datasets/manifest.json").read_text())["datasets"].items():
        for rel, digest in ds["files"].items():
            assert hashlib.sha256((RAW / name / rel).read_bytes()).hexdigest() == digest, rel


@needs_data
def test_bytedance_integrity(bytedance):
    jobs, nodes, events = bytedance
    assert jobs.job_id.is_unique and len(jobs) == 98
    assert set(nodes.status) == {"normal", "faulty"}
    assert not nodes.duplicated(["job_id", "ip"]).any()
    assert nodes.groupby("job_id").faulty.sum().min() >= 1
    known = pd.MultiIndex.from_frame(nodes[["job_id", "ip"]])
    assert pd.MultiIndex.from_frame(events[["job_id", "ip"]]).isin(known).all()


@needs_data
def test_bytedance_parquet_matches_jsonl(bytedance):
    _, nodes, events = bytedance
    n_labels = n_events = 0
    with open(RAW / "bytedance_alert_trace/data/llm_alert_trace.jsonl") as h:
        for line in h:
            job = json.loads(line)
            n_labels += len(job["ip_status"])
            n_events += len(job["events"])
    assert (n_labels, n_events) == (len(nodes), len(events))


@needs_data
def test_stepfun_pairs_completely():
    f = pair_faults(load_stepfun())
    assert len(f) == 584 and not f.isna().any().any() and (f.duration_h >= 0).all()


@needs_data
def test_mapping_covers_every_source_label_once(bytedance):
    m = pd.read_csv(MAPPING)
    assert not m.duplicated(["dataset", "source_label"]).any()
    sf = load_stepfun()
    assert set(m[m.dataset == "bytedance"].source_label) == set(bytedance[2].event)
    assert set(m[m.dataset == "stepfun"].source_label) == set(sf.Level + " / " + sf.Class)


def test_pairing_is_fifo_per_fault_type():
    rows = [("a", 1.0, "fault_start", "X"), ("a", 2.0, "fault_start", "Y"), ("a", 3.0, "fault_end", "X"), ("a", 5.0, "fault_end", "Y")]
    ev = pd.DataFrame([dict(node_id=n, event_time=t, event_type=k, Level="L", Class="C", Desc=d) for n, t, k, d in rows])
    assert pair_faults(ev).duration_h.tolist() == [48.0, 72.0]


def test_down_nodes_merges_overlap_on_one_node():
    f = pd.DataFrame({"node_id": ["a", "a", "b"], "start_day": [0.0, 1.0, 1.0], "end_day": [2.0, 3.0, 2.0]})
    d = down_nodes(f)
    assert d.down.max() == 2 and (d.down * d.width).sum() == pytest.approx(4.0)


def test_weighted_quantile():
    assert weighted_quantile(pd.Series([1, 2]), pd.Series([9.0, 1.0]), 0.5) == 1


def test_within_job_enrichment_known_values():
    # One job, 4 nodes, 1 flagged and 1 faulty on the same node: P = 1/4.
    nodes = pd.DataFrame({"job_id": ["j"] * 4, "faulty": [True, False, False, False]})
    r = within_job_enrichment(pd.Series([True, False, False, False]), nodes)
    assert r["observed"] == 1 and r["expected"] == 0.25 and r["p_greater"] == pytest.approx(0.25)


def test_raw_data_is_git_ignored():
    r = subprocess.run(["git", "check-ignore", "datasets/raw/x.json", ".env"], cwd=ROOT, capture_output=True, text=True)
    assert r.stdout.split() == ["datasets/raw/x.json", ".env"]
