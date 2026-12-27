"""Fusion of M1 (job features) and M2 (cluster state), Stage 3.7-3.8 (protocol section 11).

All fusion models use the same encoder pair, chosen on single-modality results:
TabTransformer (d 32, 2 layers) for M1 and PatchTST (patch 8, d 32, 2 layers)
for M2. They are trained end to end from scratch with ``dl.Trainer``; inputs
are (xn, xc, xm) = scaled numerics, category codes, scaled M2 tensor.

* ``EarlyFusion``           one shared Transformer over un-encoded tokens of both modalities
* ``CrossAttentionFusion``  M1 tokens query the encoded M2 tokens
* ``GatedFusion``           z = g * h1 + (1 - g) * h2, g = sigmoid(W [h1; h2] + b)
* ``late_alpha`` / ``blend``  late fusion: y = alpha * y1 + (1 - alpha) * y2

Ablations (Stage 3.9): ``ConcatFusion`` (A2), ``GatedFusion(fixed_gate=0.5)`` (A3);
``shuffled_rows`` gives the control whose M2 tensor belongs to another job.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from tevzi.features.m1 import FEATURE_GROUPS
from tevzi.models.dl import PatchTST, TabTransformer, _encoder

D, LAYERS, HEADS = 32, 2, 8          # both chosen encoders
N_STEPS, PATCH = 25, 8
HIDDEN = (512, 256)                  # MLP of the chosen TabTransformer
ALPHAS = np.round(np.arange(0, 1.0001, 0.05), 2)


def numeric_groups(columns) -> dict:
    """Column positions per token: requests, structure, group history, user history, time.
    ``columns`` are the outputs of ``NumericScaler`` (``<col>_isna`` flags join their column)."""
    groups = {"requests": [], "structure": [], "group_history": [], "user_history": [], "time": []}
    for i, col in enumerate(columns):
        c = col.removesuffix("_isna")
        if c.startswith("grp_"):
            g = "group_history"
        elif c.startswith("usr_"):
            g = "user_history"
        elif c in FEATURE_GROUPS["A_requests"]:
            g = "requests"
        elif c in FEATURE_GROUPS["B_structure"] or c in FEATURE_GROUPS["C_identity"]:
            g = "structure"
        elif c in FEATURE_GROUPS["E_time"]:
            g = "time"
        else:
            raise ValueError(f"column {col} belongs to no feature group")
        groups[g].append(i)
    assert all(groups.values())
    return groups


def _mlp(width, hidden=HIDDEN, dropout=0.1):
    layers = []
    for h in hidden:
        layers += [nn.Linear(width, h), nn.ReLU(), nn.Dropout(dropout)]
        width = h
    return nn.Sequential(*layers, nn.Linear(width, 4))


class _FusionBase(nn.Module):
    """Tokenisers and encoders shared by the fusion models.
    p_m2: dropout on the M2 tokens before fusion (the only tuned setting, protocol 11.4)."""

    def __init__(self, n_num, cards, groups, n_channels=11, p_m2=0.1):
        super().__init__()
        self.n_channels = n_channels
        self.tab = TabTransformer(n_num, cards, D, LAYERS, HEADS)
        self.tab.mlp = nn.Identity()                 # each fusion model has its own head
        self.m2 = PatchTST(N_STEPS, n_channels, PATCH, D, LAYERS, HEADS)
        self.m2.head = nn.Identity()
        self.groups = list(groups.values())
        self.m2_drop = nn.Dropout(p_m2)

    # M1 ---------------------------------------------------------------------
    def cat_tokens(self, xc):
        return torch.stack([e(xc[:, i]) for i, e in enumerate(self.tab.embs)], dim=1)

    def group_tokens(self, xn):
        return torch.stack([f(xn[:, i]) for f, i in zip(self.group_proj, self.groups)], dim=1)

    def add_group_tokens(self):
        self.group_proj = nn.ModuleList(nn.Linear(len(i), D) for i in self.groups)

    # M2 ---------------------------------------------------------------------
    def add_channel_code(self):
        """PatchTST shares weights over channels, so joint attention needs to know the channel."""
        self.chan = nn.Parameter(torch.empty(1, self.n_channels, 1, D).uniform_(-0.02, 0.02))

    def with_channel(self, t):
        b = len(t)
        return (t.reshape(b, self.n_channels, -1, D) + self.chan).reshape(b, -1, D)

    def channel_mean(self, t):
        """(B, channels * patches, d) -> (B, channels * d): mean over the patches of a channel."""
        return t.reshape(len(t), self.n_channels, -1, D).mean(2).flatten(1)


class EarlyFusion(_FusionBase):
    """Un-encoded tokens of both modalities in one sequence and one shared encoder."""

    def __init__(self, n_num, cards, groups, n_channels=11, p_m2=0.1):
        super().__init__(n_num, cards, groups, n_channels, p_m2)
        self.tab.encoder = nn.Identity()
        self.m2.encoder = nn.Identity()              # PatchTST keeps patching, projection, positions
        self.add_group_tokens()
        self.add_channel_code()
        self.shared = _encoder(D, LAYERS, HEADS)
        self.norm = nn.LayerNorm(D)
        self.n_m1 = len(cards) + len(self.groups)
        self.head = _mlp(self.n_m1 * D + n_num + n_channels * D)

    def forward(self, xn, xc, xm):
        m1 = torch.cat([self.cat_tokens(xc), self.group_tokens(xn)], dim=1)
        m2 = self.m2_drop(self.with_channel(self.m2.tokens(xm)))
        h = self.norm(self.shared(torch.cat([m1, m2], dim=1)))
        return self.head(torch.cat([h[:, :self.n_m1].flatten(1), self.tab.num_norm(xn),
                                    self.channel_mean(h[:, self.n_m1:])], dim=1))


class CrossAttentionFusion(_FusionBase):
    """The job (9 M1 tokens) attends to the cluster state (66 encoded M2 tokens)."""

    def __init__(self, n_num, cards, groups, n_channels=11, p_m2=0.1, dropout=0.1):
        super().__init__(n_num, cards, groups, n_channels, p_m2)
        self.add_group_tokens()
        self.add_channel_code()
        self.norm_q = nn.LayerNorm(D)
        self.attn = nn.MultiheadAttention(D, HEADS, dropout=dropout, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.ffn = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, 2 * D), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(2 * D, D), nn.Dropout(dropout))
        self.head = _mlp((len(cards) + len(self.groups)) * D + n_num)

    def _queries_keys(self, xn, xc, xm):
        q = torch.cat([self.tab.encoder(self.cat_tokens(xc)), self.group_tokens(xn)], dim=1)
        return q, self.m2_drop(self.with_channel(self.m2.tokens(xm)))

    def forward(self, xn, xc, xm):
        q, kv = self._queries_keys(xn, xc, xm)
        h = q + self.drop(self.attn(self.norm_q(q), kv, kv, need_weights=False)[0])
        h = h + self.ffn(h)
        return self.head(torch.cat([h.flatten(1), self.tab.num_norm(xn)], dim=1))

    def attention(self, xn, xc, xm):
        """Mean attention over heads: (B, M1 tokens, channels, patches)."""
        q, kv = self._queries_keys(xn, xc, xm)
        w = self.attn(self.norm_q(q), kv, kv, need_weights=True)[1]
        return w.reshape(len(w), w.shape[1], self.n_channels, -1)


class GatedFusion(_FusionBase):
    """Job-specific, element-wise weighting of the two modality representations."""

    def __init__(self, n_num, cards, groups, n_channels=11, p_m2=0.1, dropout=0.1, fixed_gate=None):
        super().__init__(n_num, cards, groups, n_channels, p_m2)
        h1, h = HIDDEN
        self.h1 = nn.Sequential(nn.Linear(len(cards) * D + n_num, h1), nn.ReLU(), nn.Dropout(dropout),
                                nn.Linear(h1, h), nn.LayerNorm(h))
        self.h2 = nn.Sequential(nn.Linear(n_channels * D, h), nn.LayerNorm(h))
        self.fixed_gate = fixed_gate
        if fixed_gate is None:
            self.gate = nn.Linear(2 * h, h)
        self.head = nn.Sequential(nn.ReLU(), nn.Dropout(dropout), nn.Linear(h, 4))

    def _parts(self, xn, xc, xm):
        ctx = self.tab.encoder(self.cat_tokens(xc)).flatten(1)
        a = self.h1(torch.cat([ctx, self.tab.num_norm(xn)], dim=1))
        b = self.h2(self.channel_mean(self.m2_drop(self.m2.tokens(xm))))
        if self.fixed_gate is None:
            g = torch.sigmoid(self.gate(torch.cat([a, b], dim=1)))
        else:
            g = torch.full_like(a, self.fixed_gate)
        return a, b, g

    def forward(self, xn, xc, xm):
        a, b, g = self._parts(xn, xc, xm)
        return self.head(g * a + (1 - g) * b)

    def m2_weight(self, xn, xc, xm):
        """Weight of M2 per job: 1 - mean gate over the hidden units, shape (B, 1)."""
        return 1 - self._parts(xn, xc, xm)[2].mean(1, keepdim=True)


class ConcatFusion(_FusionBase):
    """A2: both encoders kept, cross-attention replaced by concatenation."""

    def __init__(self, n_num, cards, groups, n_channels=11, p_m2=0.1):
        super().__init__(n_num, cards, groups, n_channels, p_m2)
        self.add_group_tokens()
        self.head = _mlp((len(cards) + len(self.groups)) * D + n_num + n_channels * D)

    def forward(self, xn, xc, xm):
        q = torch.cat([self.tab.encoder(self.cat_tokens(xc)), self.group_tokens(xn)], dim=1)
        m2 = self.channel_mean(self.m2_drop(self.m2.tokens(xm)))
        return self.head(torch.cat([q.flatten(1), self.tab.num_norm(xn), m2], dim=1))


# ----------------------------------------------------------------------------
# Late fusion (protocol 11.3): predictions on the scoring scales of dl.to_scoring_scale
# ----------------------------------------------------------------------------

def blend(p1, p2, alpha: float) -> np.ndarray:
    """alpha = weight of M1 (log run time or usage ratio)."""
    return alpha * np.asarray(p1, float) + (1 - alpha) * np.asarray(p2, float)


def late_alpha(target: str, y, p1, p2, alphas=ALPHAS) -> tuple[float, np.ndarray]:
    """alpha with the lowest MAE (run time in minutes, usage as ratio); ties go to M1.
    y on the scale of the predictions; rows without a label are ignored."""
    y, ok = np.asarray(y, float), np.isfinite(np.asarray(y, float))
    back = (lambda v: np.expm1(v) / 60) if target == "log_run_time" else (lambda v: v)
    mae = np.array([np.abs(back(blend(p1, p2, a)[ok]) - back(y[ok])).mean() for a in alphas])
    ties = np.flatnonzero(mae <= mae.min() * (1 + 1e-9))
    return float(alphas[ties[-1]]), mae


# ----------------------------------------------------------------------------
# Control of Stage 3.9 (protocol 12.2): same architecture, M2 of another job
# ----------------------------------------------------------------------------

def shuffled_rows(groups, seed: int) -> np.ndarray:
    """Row order that permutes rows only inside each group (group = data part x pool).
    ``X[shuffled_rows(groups, seed)]`` keeps the M2 distribution of every pool and
    part but breaks the link between a job and the cluster state it was submitted into."""
    groups, rng = np.asarray(groups), np.random.default_rng(seed)
    order = np.arange(len(groups))
    for g in np.unique(groups):
        i = np.flatnonzero(groups == g)
        order[i] = rng.permutation(i)
    return order
