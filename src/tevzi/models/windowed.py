"""Final evaluation: five chronological windows with expanding training (protocol 7.1, 12.6).

For each window every model is fitted twice:

1. *select*: train on [19, train_end), choose the number of epochs (or trees) on the
   inner validation week [train_end, test_start);
2. *final*: scalers, category codes and the model are fitted from scratch on every job
   submitted AND finished before test_start, with that number of epochs, and predict the
   test jobs [test_start, test_end).

Architectures and settings are frozen (chosen on days <= 52 in Stages 3.4-3.7).
Results are cached per window, model and seed. ``run`` never computes or prints a test
error: errors are only looked at once all runs are finished.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import torch

from tevzi.features.m1 import CATEGORICAL
from tevzi.features.m2 import CHANNELS
from tevzi.models import dl, fusion
from tevzi.models.gbm import BASE_PARAMS, EARLY_STOPPING_ROUNDS
from tevzi.models.preprocess import CategoryMap, NumericScaler

START_DAY, CLIP = 19.0, 6.0
# window: (train_end = inner validation start, test_start, test_end) in days
TEST_WINDOWS = {1: (45.0, 52.0, 55.4), 2: (48.4, 55.4, 58.8), 3: (51.8, 58.8, 62.2),
                4: (55.2, 62.2, 65.6), 5: (58.6, 65.6, np.inf)}
REHEARSAL = {0: (38.0, 45.0, 52.0)}          # "test" = the validation period, already seen


def window_rows(submit_day, end_day, window) -> dict:
    """Row positions of one window. Purging: a job is used for fitting in a phase only if
    it finished before the first day that phase predicts. Test jobs are never purged."""
    s, e = np.asarray(submit_day, float), np.asarray(end_day, float)
    train_end, test_start, test_end = window
    rows = {"train": (s >= START_DAY) & (s < train_end) & (e < train_end),
            "inner": (s >= train_end) & (s < test_start) & (e < test_start),
            "final": (s >= START_DAY) & (s < test_start) & (e < test_start),
            "test": (s >= test_start) & (s < test_end)}
    return {k: np.flatnonzero(v) for k, v in rows.items()}


# ----------------------------------------------------------------------------
# Frozen models
# ----------------------------------------------------------------------------

@dataclass(frozen=True)
class Spec:
    make: Callable            # phase -> model
    inputs: tuple             # positions in (numeric, categorical, M2)
    seeds: tuple = (0,)
    lr: float = 1e-4
    shuffle_m2: bool = False


def _fused(cls, p_m2, **kw):
    return lambda ph: cls(ph.n_num, ph.cards, ph.groups, len(CHANNELS), p_m2=p_m2, **kw)


M1, M2, BOTH, MAIN = (0, 1), (2,), (0, 1, 2), (0, 1, 2)      # MAIN: seeds of the confirmatory models
SPECS = {
    "MLP": Spec(lambda ph: dl.MLP(ph.n_num, ph.cards, 512, 3), M1, lr=1e-3),
    "TabTransformer": Spec(lambda ph: dl.TabTransformer(ph.n_num, ph.cards, 32, 2), M1, MAIN),
    "FT-Transformer": Spec(lambda ph: dl.FTTransformer(ph.n_num, ph.cards, 128, 2), M1),
    "TCN": Spec(lambda ph: dl.TCN(len(CHANNELS), 32, 4), M2, lr=1e-3),
    "TST": Spec(lambda ph: dl.TimeSeriesTransformer(25, len(CHANNELS), 64, 3), M2),
    "PatchTST": Spec(lambda ph: dl.PatchTST(25, len(CHANNELS), 8, 32), M2),
    "Early": Spec(_fused(fusion.EarlyFusion, 0.1), BOTH),
    "Cross-attention": Spec(_fused(fusion.CrossAttentionFusion, 0.1), BOTH, MAIN),
    "Gated": Spec(_fused(fusion.GatedFusion, 0.3), BOTH, MAIN),
    "Concat (A2)": Spec(_fused(fusion.ConcatFusion, 0.1), BOTH),
    "Fixed 0.5 gate (A3)": Spec(_fused(fusion.GatedFusion, 0.3, fixed_gate=0.5), BOTH, MAIN),
    "Gated, shuffled M2": Spec(_fused(fusion.GatedFusion, 0.3), BOTH, MAIN, shuffle_m2=True),
}
LATE = "Late"                                 # blend of TabTransformer and PatchTST, seed 0
GBMS = {"GBM (M1)": False, "GBM (M1 + M2 snapshot)": True}
SIMPLE = ("History", "Constant")
GBM_PARAMS = {"log_run_time": {"num_leaves": 63, "min_child_samples": 100},
              "gpu_ratio": {"num_leaves": 63, "min_child_samples": 100},
              "mem_ratio": {"num_leaves": 63, "min_child_samples": 20}}


def slug(name: str) -> str:
    return "".join(c if c.isalnum() else "_" for c in name.lower()).strip("_")


# ----------------------------------------------------------------------------
# Data of one window
# ----------------------------------------------------------------------------

class _Phase(dl.Trainer):
    """Inputs fitted on ``fit_rows`` only, with the training loop of ``dl.Trainer``."""

    def __init__(self, data, fit_rows):
        scaler = NumericScaler.fit(data.m1.iloc[fit_rows], data.num_cols)
        cmap = CategoryMap.fit(data.m1.iloc[fit_rows], CATEGORICAL)
        xn = np.clip(scaler.transform(data.m1).to_numpy(np.float32), -CLIP, CLIP)
        xm = dl.ChannelScaler.fit(data.xm[fit_rows]).transform(data.xm)
        self.device = data.device
        self.all_x = tuple(torch.from_numpy(a).to(self.device)
                           for a in (np.array(xn), np.array(cmap.transform(data.m1).to_numpy(np.int64)), xm))
        self.y = torch.from_numpy(data.y).to(self.device)
        self.norm = dl.loss_normalisers(data.y[fit_rows])
        self.n_num, self.cards = xn.shape[1], list(cmap.cardinalities.values())
        self.groups, self.cmap = fusion.numeric_groups(scaler.out_cols), cmap

    def use(self, spec, order=None):
        x = self.all_x
        if order is not None:
            x = (x[0], x[1], x[2][torch.as_tensor(order, device=self.device)])
        self.x = tuple(x[i] for i in spec.inputs)


class WindowData:
    """All jobs a window needs. ``jobs``, ``m1`` and ``xm`` (raw M2 tensor) are row-aligned.

    jobs: submit_day, end_day, pool_key, log_run_time, gpu_ratio, mem_ratio, main_plan_mem.
    ``rows['test']`` indexes this object; ``test_index`` gives positions in the input frames.
    """

    def __init__(self, jobs, m1, xm, window, out_dir, device):
        use = np.flatnonzero((jobs["submit_day"] >= START_DAY) & (jobs["submit_day"] < window[2]))
        self.jobs = jobs.iloc[use].reset_index(drop=True)
        self.xm, self.device = xm[use], device
        self.rows = window_rows(self.jobs["submit_day"], self.jobs["end_day"], window)
        self.test_index = use[self.rows["test"]]
        self.plan_mem = self.jobs["main_plan_mem"].to_numpy(float)
        self.m1 = m1.iloc[use].reset_index(drop=True)
        self.m1 = self.m1.assign(grp_mem_gb=self.m1["grp_mem_mean"] * self.plan_mem,
                                 usr_mem_gb=self.m1["usr_mem_mean"] * self.plan_mem)
        self.num_cols = [c for c in self.m1.columns if c not in ("job_name", *CATEGORICAL)]
        self.y = np.stack([self.jobs["log_run_time"].to_numpy(float), self.jobs["gpu_ratio"].to_numpy(float),
                           np.log1p(self.jobs["mem_ratio"].to_numpy(float) * self.plan_mem)], 1).astype(np.float32)
        day = self.jobs["submit_day"].to_numpy(float)
        part = np.select([day < window[0], day < window[1]], ["train", "inner"], "test")
        self.cell = np.char.add(np.char.add(part.astype(str), "|"), self.jobs["pool_key"].to_numpy().astype(str))
        self.select, self.final = _Phase(self, self.rows["train"]), _Phase(self, self.rows["final"])
        self.out = Path(out_dir)
        self.out.mkdir(parents=True, exist_ok=True)

    # cache ------------------------------------------------------------------
    def path(self, name, seed) -> Path:
        return self.out / f"{slug(name)}_seed{seed}.npz"

    def _save(self, name, seed, preds, meta, **extra):
        n = len(self.rows["test"])
        assert all(len(p) == n and np.isfinite(p).all() for p in preds.values())
        f = self.path(name, seed)
        tmp = f.with_name("tmp_" + f.name)               # an interrupted write never looks finished
        np.savez(tmp, meta=json.dumps({"name": name, "seed": seed, "n_test": n, **meta}),
                 **{t: np.asarray(p, np.float32) for t, p in preds.items()}, **extra)
        tmp.replace(f)

    # models -----------------------------------------------------------------
    def run(self, name, seed, max_epochs=40):
        """Fit one network (select, final) and store its test predictions."""
        if self.path(name, seed).exists():
            return
        spec, t0 = SPECS[name], time.time()
        order = fusion.shuffled_rows(self.cell, seed) if spec.shuffle_m2 else None
        self.select.use(spec, order)
        _, curve, best = self.select.run_epochs(lambda: spec.make(self.select), seed, self.rows["train"],
                                                max_epochs, monitor=self.rows["inner"], lr=spec.lr)
        extra = {}
        if name in ("TabTransformer", "PatchTST"):       # for the late fusion weight
            q = dl.to_scoring_scale(self.select.best_monitor_out.float().cpu().numpy(), self.plan_mem[self.rows["inner"]])
            extra = {f"inner_{t}": p.astype(np.float32) for t, p in q.items()}
        self.final.use(spec, order)
        model, _, _ = self.final.run_epochs(lambda: spec.make(self.final), seed, self.rows["final"], max(best, 1), lr=spec.lr)
        train_s, t0 = time.time() - t0, time.time()
        x = self.final._rows(self.rows["test"])[0]
        out = dl.forward_all(model, x).float().cpu().numpy()
        infer_s = time.time() - t0
        if name == "Gated":
            with torch.no_grad():
                extra["m2_weight"] = torch.cat([model.m2_weight(*(a[i:i + 8192] for a in x))
                                                for i in range(0, len(x[0]), 8192)]).cpu().numpy()[:, 0]
        params = sum(p.numel() for p in model.parameters())
        curve.to_csv(self.out / f"{slug(name)}_seed{seed}_curve.csv", index=False)
        self._save(name, seed, dl.to_scoring_scale(out, self.plan_mem[self.rows["test"]]),
                   {"best_epoch": best, "params": params, "train_s": round(train_s, 1), "infer_s": round(infer_s, 2),
                    "lr": spec.lr, "max_epochs": max_epochs, "device": torch.cuda.get_device_name(0)
                    if self.device.type == "cuda" else "cpu"}, **extra)
        self.select.x = self.final.x = None
        print(f"  {name} seed {seed}: best epoch {best}, train {train_s:.0f} s", flush=True)

    def run_late(self, seed=0):
        """Weight per target chosen on the inner validation week, applied to the test predictions."""
        if self.path(LATE, seed).exists():
            return
        a, b = (np.load(self.path(n, seed), allow_pickle=True) for n in ("TabTransformer", "PatchTST"))
        preds, alphas = {}, {}
        for t in dl.TARGETS:
            y = self.jobs[t].to_numpy(float)[self.rows["inner"]]
            alphas[t] = fusion.late_alpha(t, y, a[f"inner_{t}"], b[f"inner_{t}"])[0]
            preds[t] = fusion.blend(a[t], b[t], alphas[t])
        ma, mb = (json.loads(str(z["meta"])) for z in (a, b))
        self._save(LATE, seed, preds, {"alpha": alphas, "params": ma["params"] + mb["params"],
                                       "train_s": ma["train_s"] + mb["train_s"], "infer_s": ma["infer_s"] + mb["infer_s"]})
        print(f"  {LATE} seed {seed}: weight of M1 {alphas}", flush=True)

    def _gbm_features(self, phase, target, with_m2):
        num = self.m1[[c for c in self.num_cols if target == "mem_ratio" or c not in ("grp_mem_gb", "usr_mem_gb")]]
        cats = phase.cmap.as_category(self.m1)
        if target != "log_run_time":
            cats = cats.drop(columns="user")             # decision of Stage 3.3
        X = pd.concat([num, cats], axis=1)
        if with_m2:
            X = pd.concat([X, pd.DataFrame(self.xm[:, -1], columns=[f"m2_{c}" for c in CHANNELS])], axis=1)
        return X

    def _fit_trees(self, Xs, Xf, y, params, seed, classify=False):
        """Trees chosen on the inner week, refit on the final rows; returns the prediction for the test rows."""
        import lightgbm as lgb
        cls = lgb.LGBMClassifier if classify else lgb.LGBMRegressor
        r = {k: v[np.isfinite(y[v])] for k, v in self.rows.items() if k != "test"}
        p = {**BASE_PARAMS, **params, "random_state": seed}
        probe = cls(**p).fit(Xs.iloc[r["train"]], y[r["train"]], eval_set=[(Xs.iloc[r["inner"]], y[r["inner"]])],
                             callbacks=[lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=False)])
        best = int(probe.best_iteration_ or p["n_estimators"])
        model = cls(**{**p, "n_estimators": best}).fit(Xf.iloc[r["final"]], y[r["final"]])
        Z = Xf.iloc[self.rows["test"]]
        return (model.predict_proba(Z)[:, 1] if classify else model.predict(Z)), best

    def run_gbm(self, name, seed=0):
        """Gradient boosting with the target structure frozen in Stage 3.4."""
        if self.path(name, seed).exists():
            return
        t0, preds, trees = time.time(), {}, {}
        for t in dl.TARGETS:
            Xs, Xf = (self._gbm_features(ph, t, GBMS[name]) for ph in (self.select, self.final))
            fit = lambda y, obj, **kw: self._fit_trees(Xs, Xf, y, {**GBM_PARAMS[t], "objective": obj}, seed, **kw)
            y = self.jobs[t].to_numpy(float)
            if t == "log_run_time":
                preds[t], trees[t] = fit(y, "l2")
            elif t == "gpu_ratio":
                p_pos, _ = fit(np.where(np.isfinite(y), (y > 0).astype(float), np.nan), "binary", classify=True)
                amount, trees[t] = fit(np.where(y > 0, np.log1p(np.maximum(y, 0)), np.nan), "l1")
                preds[t] = np.where(p_pos < 0.5, 0.0, np.clip(np.expm1(amount), 0, None))
            else:
                gb, trees[t] = fit(np.log1p(y * self.plan_mem), "l2")
                preds[t] = np.clip(np.expm1(gb), 0, None) / self.plan_mem[self.rows["test"]]
        self._save(name, seed, preds, {"trees": trees, "train_s": round(time.time() - t0, 1)})
        print(f"  {name} seed {seed}: trees {trees}, {time.time() - t0:.0f} s", flush=True)

    def run_simple(self):
        """History of the group, then the user, then the training median; and the loss-optimal constant."""
        if all(self.path(n, 0).exists() for n in SIMPLE):
            return
        f, te = self.rows["final"], self.rows["test"]
        cols = {"log_run_time": "rt_last2", "gpu_ratio": "gpu_mean", "mem_ratio": "mem_mean"}
        z = self.m1.iloc[te]
        self._save("History", 0, {t: z[f"grp_{c}"].fillna(z[f"usr_{c}"]).fillna(self.jobs[t].iloc[f].median()).to_numpy(float)
                                  for t, c in cols.items()}, {})
        out = dl.constant_outputs(self.y[f], np.zeros(len(f)), np.zeros(len(te)))
        self._save("Constant", 0, dl.to_scoring_scale(out, self.plan_mem[te]), {})

    def run_all(self, max_epochs=40, full=()):
        """Everything of this window; finished runs are skipped. ``full``: models that keep 40 epochs
        when ``max_epochs`` is reduced for the rehearsal."""
        self.run_simple()
        for name in GBMS:
            self.run_gbm(name)
        todo = [(n, s) for n, spec in SPECS.items() for s in spec.seeds]
        for i, (n, s) in enumerate(todo, 1):
            self.run(n, s, 40 if n in full else max_epochs)
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
        self.run_late()


def expected_runs() -> list:
    """(model, seed) pairs every window must contain before results are opened."""
    return ([(n, 0) for n in (*SIMPLE, *GBMS)] + [(n, s) for n, spec in SPECS.items() for s in spec.seeds] + [(LATE, 0)])


def missing_runs(folder, windows) -> list:
    return [(w, n, s) for w in windows for n, s in expected_runs()
            if not (Path(folder) / f"window{w}" / f"{slug(n)}_seed{s}.npz").exists()]
