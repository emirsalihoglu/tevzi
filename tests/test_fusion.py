"""Quick checks of the fusion models (tiny data, seconds on CPU)."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from tevzi.features.m1 import CATEGORICAL, FEATURE_GROUPS
from tevzi.models import dl
from tevzi.models.fusion import (ConcatFusion, CrossAttentionFusion, EarlyFusion, GatedFusion, blend,
                                 late_alpha, numeric_groups, shuffled_rows)

COLS = [c for g in FEATURE_GROUPS.values() for c in g if c not in CATEGORICAL]
COLS += ["grp_mem_gb", "usr_mem_gb", "grp_rt_mean_isna", "usr_rt_std_isna"]
GROUPS, CARDS, CH = numeric_groups(COLS), [6, 10, 40, 10], 11
MODELS = {"early": lambda: EarlyFusion(len(COLS), CARDS, GROUPS),
          "cross": lambda: CrossAttentionFusion(len(COLS), CARDS, GROUPS),
          "gated": lambda: GatedFusion(len(COLS), CARDS, GROUPS),
          "fixed": lambda: GatedFusion(len(COLS), CARDS, GROUPS, fixed_gate=0.5),
          "concat": lambda: ConcatFusion(len(COLS), CARDS, GROUPS)}


def inputs(n=16):
    return (torch.randn(n, len(COLS)), torch.stack([torch.randint(0, k, (n,)) for k in CARDS], 1),
            torch.randn(n, 25, CH))


def test_numeric_groups_cover_every_column_once():
    assert sorted(i for g in GROUPS.values() for i in g) == list(range(len(COLS)))
    with pytest.raises(ValueError):
        numeric_groups([*COLS, "unknown"])


@pytest.mark.parametrize("name", MODELS)
def test_every_input_and_parameter_is_used(name):
    torch.manual_seed(0)
    model = MODELS[name]()
    xn, xc, xm = inputs()
    out = model(xn, xc, xm)
    assert out.shape == (16, 4)
    out.pow(2).sum().backward()
    assert all(p.grad is not None for p in model.parameters())
    model.eval()
    base = model(xn, xc, xm)
    assert not torch.allclose(base, model(xn + torch.randn_like(xn), xc, xm))
    assert not torch.allclose(base, model(xn, (xc + 1) % 6, xm))
    assert not torch.allclose(base, model(xn, xc, xm + 1))
    swapped = xm[:, :, torch.randperm(CH)]                  # the model knows which channel is which
    assert not torch.allclose(base, model(xn, xc, swapped))


def test_gate_and_attention_are_weights():
    x = inputs()
    w = MODELS["gated"]().eval().m2_weight(*x)
    assert w.shape == (16, 1) and ((w > 0) & (w < 1)).all()
    assert torch.allclose(MODELS["fixed"]().eval().m2_weight(*x), torch.tensor(0.5))
    a = MODELS["cross"]().eval().attention(*x)
    assert a.shape == (16, 9, CH, 6) and torch.allclose(a.sum((2, 3)), torch.ones(16, 9), atol=1e-5)


def test_late_alpha_picks_the_better_modality_and_ties_go_to_m1():
    rng = np.random.default_rng(0)
    y = rng.normal(6, 2, 4000)
    good, bad = y + rng.normal(0, 0.1, 4000), rng.normal(6, 2, 4000)
    assert late_alpha("log_run_time", y, good, bad)[0] >= 0.9
    assert late_alpha("gpu_ratio", y, bad, good)[0] <= 0.1
    y[:100] = np.nan
    assert late_alpha("mem_ratio", y, good, good)[0] == 1.0
    assert np.allclose(blend(good, bad, 1.0), good)


def test_saved_model_and_inner_outputs(tmp_path):
    rng = np.random.default_rng(0)
    n = 700
    x = (rng.normal(size=(n, len(COLS))).astype(np.float32),
         np.stack([rng.integers(0, k, n) for k in CARDS], 1), rng.normal(size=(n, 25, CH)).astype(np.float32))
    y = np.stack([6 + x[0][:, 0], np.where(x[2][:, -1, 1] > 0, rng.uniform(0.1, 1, n), 0.0), 1 + x[0][:, 1]], 1)
    va = np.arange(600, n)
    t = dl.Trainer(x, y, np.arange(600), np.arange(500, 600), va, np.full(100, 29.3), tmp_path, torch.device("cpu"))
    preds, _ = t.run("gated", MODELS["gated"], 0, max_epochs=2, save_model=True, lr=1e-3, batch=128)
    out = dl.forward_all(t.load_model("gated", MODELS["gated"], 0), t._rows(va)[0]).numpy()
    assert np.allclose(out[:, 0], preds["log_run_time"], atol=1e-5)
    assert t.inner_outputs("gated", MODELS["gated"], 0, lr=1e-3, batch=128).shape == (100, 4)


def test_shuffled_rows_stay_inside_their_group():
    groups = np.random.default_rng(0).choice(["train|T4", "train|V100", "val|V100"], 600)
    order = shuffled_rows(groups, 0)
    assert sorted(order) == list(range(600))
    assert (groups[order] == groups).all()
    assert (order == np.arange(600)).mean() < 0.05
    assert (order == shuffled_rows(groups, 0)).all() and (order != shuffled_rows(groups, 1)).any()
