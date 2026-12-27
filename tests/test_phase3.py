"""Phase 3 baselines: scoring, ties, grouping, the ceiling, and the committed numbers."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import phase3_localization as loc  # noqa: E402
from common import BD_RAW, SF_RAW  # noqa: E402

RESULT = pd.read_csv(ROOT / "analysis/phase3/localization.csv")


def test_hit_resolves_ties_exactly():
    y = np.array([True, False, False, False])
    assert loc.hit(np.zeros(4), y, 1) == pytest.approx(0.25)
    assert loc.hit(np.array([1, 1, 0, 0]), y, 1) == pytest.approx(0.5)
    assert loc.hit(np.array([0, 3, 2, 1]), y, 3) == 0
    assert loc.hit(np.array([5, 3, 2, 1]), y, 1) == 1
    assert loc.hit(np.zeros(4), y, 10) == 1


def test_groups_join_chains():
    g = loc.job_groups(pd.Series({"a": {1, 2}, "b": {1, 2, 3}, "c": {2, 3}, "d": {9}}), 0.5)
    assert g["a"] == g["b"] == g["c"] != g["d"]


def test_ceiling():
    n = pd.DataFrame({"job_id": ["a"] * 4 + ["b"] * 4, "alerting": [1, 0, 0, 0] * 2, "faulty": [1, 0, 0, 0, 0, 1, 0, 0]}).astype({"alerting": bool, "faulty": bool})
    assert loc.ceiling(n, 1).tolist() == pytest.approx([1.0, 1 / 3])


def test_ranking_learns_a_separable_signal():
    job = np.repeat(np.arange(30), 5)
    y = np.tile([1.0, 0, 0, 0, 0], 30)
    assert loc.conditional_logit(y[:, None], y, job)[0] > 1


def test_no_method_beats_the_ceiling():
    top = RESULT[RESULT.method.str.startswith("CEILING")].set_index("k").expected_hits
    rest = RESULT[~RESULT.method.str.startswith(("CEILING", "leak check"))]
    assert (rest.expected_hits <= rest.k.map(top)).all()


@pytest.mark.skipif(not (BD_RAW / "data/events.parquet").exists(), reason="run scripts/download_data.py first")
def test_committed_localization_numbers_reproduce():
    n, _ = loc.node_table()
    y = n.faulty.to_numpy()
    s = n.kinds.fillna(0).to_numpy()
    got = sum(loc.hit(s[i], y[i], 1) for i in (d.index.to_numpy() for _, d in n.groupby("job_id")))
    want = RESULT.query("method == 'distinct alert types' and k == 1").expected_hits.item()
    assert got == pytest.approx(want, abs=1e-3)
    assert loc.ceiling(n, 1).sum() == pytest.approx(RESULT.query("method == 'CEILING for any method' and k == 1").expected_hits.item(), abs=1e-3)


@pytest.mark.skipif(not (SF_RAW / "fault_trace.json").exists(), reason="run scripts/download_data.py first")
def test_repeat_fault_numbers_reproduce():
    import phase3_repeat_faults as rep
    f = rep.table()
    want = pd.read_csv(ROOT / "analysis/phase3/repeat_faults.csv").set_index("rule")
    assert {k: int((m & f.repeat).sum()) for k, m in rep.rules(f).items()} == want.flagged_and_repeated.to_dict()
