"""Checks of the final evaluation windows (small data, seconds on CPU)."""

import json

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from tevzi.data.split import BURST_DAYS
from tevzi.features.m1 import CATEGORICAL, FEATURE_GROUPS
from tevzi.models import windowed as w


def _jobs(n=1500, seed=0):
    rng = np.random.default_rng(seed)
    day, rt = np.sort(rng.uniform(15, 69, n)), np.exp(rng.normal(6, 2, n))
    jobs = pd.DataFrame({"submit_day": day, "end_day": day + rt / 86400, "pool_key": rng.choice(["ALL", "T4", "V100"], n),
                         "log_run_time": np.log1p(rt), "gpu_ratio": np.where(rng.random(n) < .3, 0, rng.exponential(.2, n)),
                         "mem_ratio": rng.exponential(.3, n), "main_plan_mem": 29.3})
    jobs.loc[::20, ["gpu_ratio", "mem_ratio"]] = np.nan
    m1 = pd.DataFrame({c: rng.choice(list("abcd"), n) if c in CATEGORICAL else rng.exponential(1, n)
                       for g in FEATURE_GROUPS.values() for c in g})
    m1.loc[::7, ["grp_rt_last2", "grp_mem_mean"]] = np.nan
    return jobs, m1, rng.exponential(0.05, (n, 25, 11)).astype(np.float32)


def test_windows_tile_the_test_period_and_hold_the_burst():
    v = list(w.TEST_WINDOWS.values())
    assert v[0][1] == 52 and v[-1][2] == np.inf
    assert all(a[2] == b[1] for a, b in zip(v, v[1:]))
    assert all(np.isclose(b[1] - b[0], 7) for b in v)
    assert v[2][1] <= BURST_DAYS[0] and BURST_DAYS[1] <= v[2][2]


@pytest.mark.parametrize("window", w.TEST_WINDOWS.values())
def test_no_fitting_row_reaches_into_what_is_predicted(window):
    jobs, _, _ = _jobs(20000)
    s, e, r = jobs["submit_day"].to_numpy(), jobs["end_day"].to_numpy(), w.window_rows(jobs["submit_day"], jobs["end_day"], window)
    assert e[r["train"]].max() < window[0] <= s[r["inner"]].min()
    assert e[r["inner"]].max() < window[1] and e[r["final"]].max() < window[1] <= s[r["test"]].min()
    assert set(r["train"]) | set(r["inner"]) <= set(r["final"]) and not set(r["final"]) & set(r["test"])


def test_future_labels_do_not_change_the_predictions(tmp_path):
    jobs, m1, xm = _jobs()
    window, preds = w.TEST_WINDOWS[1], []
    for k in range(2):
        j = jobs.copy()
        if k:                                       # corrupt every label that is unknown at the test start
            late = j["end_day"] >= window[1]
            j.loc[late, ["log_run_time", "gpu_ratio", "mem_ratio"]] = 9.0
        d = w.WindowData(j, m1, xm, window, tmp_path / str(k), torch.device("cpu"))
        d.run_simple()
        d.run("MLP", 0, max_epochs=2)
        d.run("Gated, shuffled M2", 0, max_epochs=1)
        preds.append([np.load(d.path(n, 0), allow_pickle=True)["log_run_time"] for n in ("History", "Constant", "MLP", "Gated, shuffled M2")])
    for a, b in zip(*preds):
        assert np.array_equal(a, b)


def test_late_fusion_and_missing_runs(tmp_path):
    jobs, m1, xm = _jobs()
    d = w.WindowData(jobs, m1, xm, w.TEST_WINDOWS[5], tmp_path / "window5", torch.device("cpu"))
    for n in ("TabTransformer", "PatchTST"):
        d.run(n, 0, max_epochs=1)
    d.run_late()
    meta = json.loads(str(np.load(d.path("Late", 0), allow_pickle=True)["meta"]))
    assert set(meta["alpha"]) == {"log_run_time", "gpu_ratio", "mem_ratio"}
    left = w.missing_runs(tmp_path, [5])
    assert len(left) == len(w.expected_runs()) - 3 and (5, "Late", 0) not in left
