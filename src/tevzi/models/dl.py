"""Deep learning toolkit for Stage 3 (protocol sections 9 and 10).

One multi-task network per model with 4 outputs: log1p run time, GPU logit
(P(use > 0)), log1p GPU amount for jobs that use the GPU, log1p peak memory in
GB. The training loop is the one of notebook 07 (Stage 3.5), generalised to
models with any tuple of inputs so that M1, M2 and fusion models share it.

Everything fitted here (loss normalisers, channel scaling, constants) uses
training rows only.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats

from tevzi.evaluation.metrics import sjf_regret, usage_metrics

TARGETS = ["log_run_time", "gpu_ratio", "mem_ratio"]
LOSS_WEIGHTS = {"rt": 1.0, "gpu_bce": 0.5, "gpu_l1": 0.5, "gb": 1.0}


# ----------------------------------------------------------------------------
# M2 channel scaling (protocol 10.2)
# ----------------------------------------------------------------------------

@dataclass
class ChannelScaler:
    """Per channel: optional log1p(x / s) for heavy tails, standardise, clip.

    s is the training median of the positive values, so the log acts at the
    scale where the channel lives (plain log1p is linear for values << 1).
    """
    scale: np.ndarray      # s per channel; NaN = no log
    mean: np.ndarray
    std: np.ndarray
    clip: float = 6.0

    @classmethod
    def fit(cls, X: np.ndarray, skew_threshold: float = 2.0, clip: float = 6.0) -> "ChannelScaler":
        rows = X.reshape(-1, X.shape[-1])
        scale, mean, std = [], [], []
        for c in range(rows.shape[1]):
            x = rows[:, c].astype(np.float64)
            s = np.nan
            if x.min() >= 0 and x.std() > 0 and stats.skew(x) > skew_threshold:
                s = float(np.median(x[x > 0]))
                x = np.log1p(x / s)
            sd = float(x.std())
            scale.append(s)
            mean.append(float(x.mean()))
            std.append(sd if sd > 0 else 1.0)
        return cls(np.array(scale), np.array(mean), np.array(std), clip)

    def transform(self, X: np.ndarray) -> np.ndarray:
        out = np.empty(X.shape, np.float32)
        for c in range(X.shape[-1]):
            x = X[..., c].astype(np.float64)
            if np.isfinite(self.scale[c]):
                x = np.log1p(np.clip(x, 0, None) / self.scale[c])
            out[..., c] = np.clip((x - self.mean[c]) / self.std[c], -self.clip, self.clip)
        assert np.isfinite(out).all()
        return out


# ----------------------------------------------------------------------------
# Loss, training, prediction
# ----------------------------------------------------------------------------

def loss_normalisers(y: np.ndarray) -> dict:
    """Loss of the best constant prediction on training rows.
    y: (n, 3) = log1p run time, GPU ratio, log1p GB; NaN = no label."""
    g = y[:, 1][np.isfinite(y[:, 1])]
    p0 = (g > 0).mean()
    lp = np.log1p(g[g > 0])
    return {"rt": float(np.var(y[:, 0])),
            "gpu_bce": float(-(p0 * np.log(p0) + (1 - p0) * np.log(1 - p0))),
            "gpu_l1": float(np.mean(np.abs(lp - np.median(lp)))),
            "gb": float(np.nanvar(y[:, 2]))}


def multitask_loss(out: torch.Tensor, y: torch.Tensor, norm: dict) -> torch.Tensor:
    parts = {"rt": F.mse_loss(out[:, 0], y[:, 0])}
    g = torch.isfinite(y[:, 1])
    parts["gpu_bce"] = F.binary_cross_entropy_with_logits(out[g, 1], (y[g, 1] > 0).float())
    p = g & (torch.nan_to_num(y[:, 1]) > 0)
    parts["gpu_l1"] = F.l1_loss(out[p, 2], torch.log1p(y[p, 1]))
    m = torch.isfinite(y[:, 2])
    parts["gb"] = F.mse_loss(out[m, 3], y[m, 2])
    return sum(LOSS_WEIGHTS[k] * v / norm[k] for k, v in parts.items())


@torch.no_grad()
def forward_all(model, inputs, batch: int = 8192) -> torch.Tensor:
    model.eval()
    return torch.cat([model(*(x[i:i + batch] for x in inputs)) for i in range(0, len(inputs[0]), batch)])


def to_scoring_scale(out: np.ndarray, plan_mem: np.ndarray) -> dict:
    """Network outputs -> log run time, GPU ratio (hurdle), memory ratio."""
    p_gpu = np.where(1 / (1 + np.exp(-out[:, 1])) < 0.5, 0.0, np.expm1(out[:, 2]))
    preds = {"log_run_time": out[:, 0], "gpu_ratio": np.clip(p_gpu, 0, None),
             "mem_ratio": np.clip(np.expm1(out[:, 3]), 0, None) / plan_mem}
    assert all(np.isfinite(p).all() for p in preds.values())
    return preds


class Trainer:
    """Early stopping on the inner hold-out, refit on all training rows, cache on disk.

    inputs : tuple of arrays, one row per job (training and validation rows)
    y      : (n, 3) targets on the training scales
    train, inner, val : row indices (inner is the hold-out part of train)
    """

    def __init__(self, inputs, y, train, inner, val, plan_mem_val, out_dir, device):
        self.x = tuple(torch.from_numpy(a).to(device) for a in inputs)
        self.y = torch.from_numpy(y.astype(np.float32)).to(device)
        self.train, self.inner, self.val = (np.asarray(i) for i in (train, inner, val))
        self.fit_rows = np.setdiff1d(self.train, self.inner)
        self.norm = loss_normalisers(y[self.train])
        self.plan_mem_val, self.out, self.device = plan_mem_val, Path(out_dir), device
        self.out.mkdir(parents=True, exist_ok=True)

    def _rows(self, idx):
        i = torch.as_tensor(idx, device=self.device)
        return tuple(x[i] for x in self.x), self.y[i]

    def run_epochs(self, make_model, seed, rows, n_epochs, monitor=None, lr=1e-3, wd=1e-5,
                   batch=1024, patience=4):
        torch.manual_seed(seed)
        np.random.seed(seed)
        model = make_model().to(self.device)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
        x, y = self._rows(rows)
        mon = self._rows(monitor) if monitor is not None else None
        gen = torch.Generator(device="cpu").manual_seed(seed)
        hist, best, best_ep, wait = [], np.inf, 0, 0
        for ep in range(1, n_epochs + 1):
            model.train()
            order = torch.randperm(len(y), generator=gen).to(self.device)
            total = 0.0
            for i in range(0, len(order), batch):
                b = order[i:i + batch]
                loss = multitask_loss(model(*(a[b] for a in x)), y[b], self.norm)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                total += loss.item() * len(b)
            row = {"epoch": ep, "train_loss": total / len(y)}
            if mon is not None:
                mon_out = forward_all(model, mon[0])
                row["inner_loss"] = multitask_loss(mon_out, mon[1], self.norm).item()
                if row["inner_loss"] < best - 1e-4:
                    best, best_ep, wait = row["inner_loss"], ep, 0
                    self.best_monitor_out = mon_out      # hold-out outputs at the best epoch
                else:
                    wait += 1
            hist.append(row)
            if mon is not None and wait >= patience:
                break
        return model, pd.DataFrame(hist), best_ep

    def run(self, name, make_model, seed, max_epochs=40, save_model=False, **kw):
        """Validation predictions and metadata of one setting and seed (cached).
        save_model: also keep the refitted weights (read back with ``load_model``)."""
        f = self.out / f"{name}_seed{seed}.npz"
        if f.exists():
            z = np.load(f, allow_pickle=True)
            return {t: z[t] for t in TARGETS}, json.loads(str(z["meta"]))
        t0 = time.time()
        _, curve, best_ep = self.run_epochs(make_model, seed, self.fit_rows, max_epochs, monitor=self.inner, **kw)
        model, _, _ = self.run_epochs(make_model, seed, self.train, max(best_ep, 1), **kw)
        train_s = time.time() - t0
        t0 = time.time()
        out = forward_all(model, self._rows(self.val)[0]).float().cpu().numpy()
        infer_s = time.time() - t0
        preds = to_scoring_scale(out, self.plan_mem_val)
        meta = {"name": name, "seed": seed, "best_epoch": best_ep, "train_s": round(train_s, 1),
                "infer_s": round(infer_s, 2), "params": sum(p.numel() for p in model.parameters()), **kw,
                "device": torch.cuda.get_device_name(0) if self.device.type == "cuda" else "cpu"}
        curve.assign(name=name, seed=seed).to_csv(self.out / f"{name}_seed{seed}_curve.csv", index=False)
        if save_model:
            torch.save(model.state_dict(), self.out / f"{name}_seed{seed}.pt")
        np.savez(f, meta=json.dumps(meta), **preds)
        print(f"  {name} seed {seed}: best epoch {best_ep}, {meta['params']:,} params, train {train_s:.0f} s", flush=True)
        return preds, meta

    def load_model(self, name, make_model, seed):
        """Refitted model saved by ``run(..., save_model=True)``."""
        model = make_model().to(self.device)
        model.load_state_dict(torch.load(self.out / f"{name}_seed{seed}.pt", map_location=self.device))
        return model.eval()

    def inner_outputs(self, name, make_model, seed, **kw) -> np.ndarray:
        """Network outputs on the inner hold-out from a model that has not seen it (cached).
        Same seed and best epoch as the finished ``run``; used to fit late fusion weights."""
        f = self.out / f"{name}_seed{seed}_inner.npy"
        if f.exists():
            return np.load(f)
        z = np.load(self.out / f"{name}_seed{seed}.npz", allow_pickle=True)
        best_ep = max(json.loads(str(z["meta"]))["best_epoch"], 1)
        model, _, _ = self.run_epochs(make_model, seed, self.fit_rows, best_ep, **kw)
        out = forward_all(model, self._rows(self.inner)[0]).float().cpu().numpy()
        np.save(f, out)
        print(f"  {name} seed {seed}: inner hold-out predictions ready ({best_ep} epochs)", flush=True)
        return out


# ----------------------------------------------------------------------------
# Scoring (same metrics as notebooks 06 and 07)
# ----------------------------------------------------------------------------

def score(tgt: str, p: np.ndarray, V: pd.DataFrame, subsets: dict) -> pd.DataFrame:
    """Metrics per subset. 'main' = run time MAE in minutes / usage ratio MAE.
    V: validation rows with run_time, log_run_time, submit, gpu_ratio, mem_ratio, main_plan_mem."""
    rows = []
    for sub, m in subsets.items():
        if not m.any():
            continue
        if tgt == "log_run_time":
            y_s, y_l, p_s = V["run_time"].to_numpy(float)[m], V["log_run_time"].to_numpy(float)[m], np.expm1(p[m])
            err = p_s - y_s
            rows.append({"subset": sub, "main": np.abs(err).mean() / 60, "rmse_min": np.sqrt((err ** 2).mean()) / 60,
                         "r2": 1 - (err ** 2).sum() / ((y_s - y_s.mean()) ** 2).sum(),
                         "log_mae": np.abs(p[m] - y_l).mean(),
                         "tail_share": (np.abs(p[m] - y_l) > 1).mean(),
                         "spearman": stats.spearmanr(p[m], y_l)[0] if np.ptp(p[m]) > 0 else np.nan,
                         "sjf_regret": sjf_regret(y_s, p[m], V["submit"].to_numpy()[m])["regret"]})
        else:
            y = V[tgt].to_numpy(float)
            ok = m & np.isfinite(y)
            u = usage_metrics(y[ok], p[ok])
            row = {"subset": sub, "main": u["mae"], "under_rate": u["under_rate"], "mean_shortfall": u["mean_shortfall"]}
            if tgt == "mem_ratio":
                row["mae_gb"] = np.abs((p[ok] - y[ok]) * V["main_plan_mem"].to_numpy(float)[ok]).mean()
            rows.append(row)
    return pd.DataFrame(rows)


def constant_outputs(y: np.ndarray, groups_train: np.ndarray, groups_eval: np.ndarray) -> np.ndarray:
    """Network-style outputs without any input: the loss-optimal constant per group.
    One group for all rows = the plain constant; pool keys = one constant per pool."""
    out = np.empty((len(groups_eval), 4))
    for g in np.unique(groups_eval):
        t = y[groups_train == g]
        u = t[:, 1][np.isfinite(t[:, 1])]
        p0 = np.clip((u > 0).mean(), 1e-6, 1 - 1e-6)
        out[groups_eval == g] = [t[:, 0].mean(), np.log(p0 / (1 - p0)),
                                 np.median(np.log1p(u[u > 0])), np.nanmean(t[:, 2])]
    return out


# ----------------------------------------------------------------------------
# M1 models (as trained in notebook 07)
# ----------------------------------------------------------------------------

def _encoder(d, n_layers, heads=8, dropout=0.1):
    layer = nn.TransformerEncoderLayer(d, heads, dim_feedforward=2 * d, dropout=dropout,
                                       activation="gelu", batch_first=True, norm_first=True)
    return nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)


class MLP(nn.Module):
    """Category embeddings + scaled numerics -> ReLU blocks -> 4 outputs."""

    def __init__(self, n_num, cards, width, depth, dropout=0.1):
        super().__init__()
        self.embs = nn.ModuleList(nn.Embedding(k, min(16, (k + 1) // 2)) for k in cards)
        d = n_num + sum(e.embedding_dim for e in self.embs)
        layers = []
        for _ in range(depth):
            layers += [nn.Linear(d, width), nn.ReLU(), nn.Dropout(dropout)]
            d = width
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(d, 4)

    def forward(self, xn, xc):
        z = torch.cat([xn] + [e(xc[:, i]) for i, e in enumerate(self.embs)], dim=1)
        return self.head(self.body(z))


class FTTransformer(nn.Module):
    """Every feature is a token (numeric: x * w + b, categorical: embedding); CLS token -> 4 outputs."""

    def __init__(self, n_num, cards, d, n_layers, heads=8, dropout=0.1):
        super().__init__()
        self.num_w = nn.Parameter(torch.empty(n_num, d).uniform_(-d ** -0.5, d ** -0.5))
        self.num_b = nn.Parameter(torch.empty(n_num, d).uniform_(-d ** -0.5, d ** -0.5))
        self.embs = nn.ModuleList(nn.Embedding(k, d) for k in cards)
        self.cls = nn.Parameter(torch.empty(1, 1, d).uniform_(-d ** -0.5, d ** -0.5))
        self.encoder = _encoder(d, n_layers, heads, dropout)
        self.out = nn.Sequential(nn.LayerNorm(d), nn.ReLU(), nn.Linear(d, 4))

    def tokens(self, xn, xc):
        t_num = xn.unsqueeze(-1) * self.num_w + self.num_b
        t_cat = torch.stack([e(xc[:, i]) for i, e in enumerate(self.embs)], dim=1)
        return torch.cat([self.cls.expand(len(xn), -1, -1), t_num, t_cat], dim=1)

    def forward(self, xn, xc):
        return self.out(self.encoder(self.tokens(xn, xc))[:, 0])


class TabTransformer(nn.Module):
    """Transformer over categorical tokens; contextual tokens + normalised numerics -> MLP -> 4 outputs."""

    def __init__(self, n_num, cards, d, n_layers, heads=8, dropout=0.1, hidden=(512, 256)):
        super().__init__()
        self.embs = nn.ModuleList(nn.Embedding(k, d) for k in cards)
        self.encoder = _encoder(d, n_layers, heads, dropout)
        self.num_norm = nn.LayerNorm(n_num)
        layers, width = [], d * len(cards) + n_num
        for h in hidden:
            layers += [nn.Linear(width, h), nn.ReLU(), nn.Dropout(dropout)]
            width = h
        self.mlp = nn.Sequential(*layers, nn.Linear(width, 4))

    def forward(self, xn, xc):
        ctx = self.encoder(torch.stack([e(xc[:, i]) for i, e in enumerate(self.embs)], dim=1))
        return self.mlp(torch.cat([ctx.flatten(1), self.num_norm(xn)], dim=1))


# ----------------------------------------------------------------------------
# M2 models (protocol 10.4). Input: (batch, steps, channels), oldest step first.
# ``tokens`` returns (batch, n_tokens, d) for the fusion models.
# ----------------------------------------------------------------------------

class _CausalBlock(nn.Module):
    """Two dilated causal convolutions with a residual connection."""

    def __init__(self, c_in, c_out, kernel, dilation, dropout):
        super().__init__()
        wn = nn.utils.parametrizations.weight_norm
        self.pad = (kernel - 1) * dilation
        self.conv1 = wn(nn.Conv1d(c_in, c_out, kernel, dilation=dilation))
        self.conv2 = wn(nn.Conv1d(c_out, c_out, kernel, dilation=dilation))
        self.drop = nn.Dropout(dropout)
        self.skip = nn.Conv1d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x):
        h = self.drop(F.relu(self.conv1(F.pad(x, (self.pad, 0)))))
        h = self.drop(F.relu(self.conv2(F.pad(h, (self.pad, 0)))))
        return F.relu(h + self.skip(x))


class TCN(nn.Module):
    """Temporal convolutional network; dilation doubles per level, last step -> 4 outputs."""

    def __init__(self, n_channels, width, levels, kernel=3, dropout=0.1):
        super().__init__()
        self.receptive_field = 1 + 2 * (kernel - 1) * (2 ** levels - 1)
        self.blocks = nn.Sequential(*(
            _CausalBlock(n_channels if i == 0 else width, width, kernel, 2 ** i, dropout) for i in range(levels)))
        self.head = nn.Linear(width, 4)

    def tokens(self, x):
        return self.blocks(x.transpose(1, 2)).transpose(1, 2)

    def forward(self, x):
        return self.head(self.tokens(x)[:, -1])


class PatchTST(nn.Module):
    """Channel-independent patch Transformer (shared weights over channels), flatten head.
    No per-sample normalisation: the level of the series is the information here."""

    def __init__(self, n_steps, n_channels, patch, d, n_layers=2, heads=8, dropout=0.1):
        super().__init__()
        self.patch, self.stride = patch, patch // 2
        self.n_patches = (n_steps + self.stride - patch) // self.stride + 1
        self.proj = nn.Linear(patch, d)
        self.pos = nn.Parameter(torch.empty(1, self.n_patches, d).uniform_(-0.02, 0.02))
        self.drop = nn.Dropout(dropout)
        self.encoder = _encoder(d, n_layers, heads, dropout)
        self.norm = nn.LayerNorm(d)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(n_channels * self.n_patches * d, 4))

    def tokens(self, x):
        """(B, channels * patches, d), channel by channel."""
        b, _, c = x.shape
        s = F.pad(x.transpose(1, 2), (0, self.stride), mode="replicate")       # repeat the last step
        p = s.unfold(2, self.patch, self.stride).reshape(b * c, self.n_patches, self.patch)
        h = self.norm(self.encoder(self.drop(self.proj(p) + self.pos)))
        return h.reshape(b, c * self.n_patches, -1)

    def forward(self, x):
        return self.head(self.tokens(x).flatten(1))


class TimeSeriesTransformer(nn.Module):
    """Every time step is a token; learned positions; all outputs flattened -> 4 outputs."""

    def __init__(self, n_steps, n_channels, d, n_layers, heads=8, dropout=0.1):
        super().__init__()
        self.proj = nn.Linear(n_channels, d)
        self.pos = nn.Parameter(torch.empty(1, n_steps, d).uniform_(-0.02, 0.02))
        self.drop = nn.Dropout(dropout)
        self.encoder = _encoder(d, n_layers, heads, dropout)
        self.norm = nn.LayerNorm(d)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(n_steps * d, 4))

    def tokens(self, x):
        return self.norm(self.encoder(self.drop(self.proj(x) + self.pos)))

    def forward(self, x):
        return self.head(self.tokens(x).flatten(1))


class SnapshotMLP(nn.Module):
    """N = 0 ablation: only the last step (exact state at submission)."""

    def __init__(self, n_channels, width=256, depth=2, dropout=0.1):
        super().__init__()
        layers, d = [], n_channels
        for _ in range(depth):
            layers += [nn.Linear(d, width), nn.ReLU(), nn.Dropout(dropout)]
            d = width
        self.net = nn.Sequential(*layers, nn.Linear(d, 4))

    def forward(self, x):
        return self.net(x[:, -1])
