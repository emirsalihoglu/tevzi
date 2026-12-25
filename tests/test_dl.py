"""Quick checks of the deep learning toolkit (tiny data, seconds on CPU)."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from tevzi.models.dl import (TARGETS, TCN, ChannelScaler, PatchTST, SnapshotMLP, TimeSeriesTransformer,
                             Trainer, constant_outputs)

STEPS, CH = 25, 11
MODELS = {"tcn3": lambda: TCN(CH, 32, 3), "tcn4": lambda: TCN(CH, 64, 4),
          "patch4": lambda: PatchTST(STEPS, CH, 4, 32), "patch8": lambda: PatchTST(STEPS, CH, 8, 64),
          "tst": lambda: TimeSeriesTransformer(STEPS, CH, 32, 2), "snap": lambda: SnapshotMLP(CH)}


@pytest.mark.parametrize("name", MODELS)
def test_output_shape_and_last_step_is_used(name):
    torch.manual_seed(0)
    model = MODELS[name]().eval()
    x = torch.randn(8, STEPS, CH)
    out = model(x)
    assert out.shape == (8, 4) and torch.isfinite(out).all()
    x2 = x.clone()
    x2[:, -1] += 1.0
    assert not torch.allclose(out, model(x2))
    # the oldest step reaches the output, except in the snapshot model
    x3 = x.clone()
    x3[:, 0] += 5.0
    assert torch.allclose(out, model(x3)) == (name == "snap")


def test_tcn_is_causal_and_covers_the_window():
    model = TCN(CH, 32, 3).eval()
    assert model.receptive_field >= STEPS
    x = torch.randn(4, STEPS, CH)
    x2 = x.clone()
    x2[:, 15:] += 3.0
    a, b = model.tokens(x), model.tokens(x2)
    assert torch.allclose(a[:, :15], b[:, :15], atol=1e-6) and not torch.allclose(a[:, 15:], b[:, 15:])


def test_channel_scaler_tames_heavy_tail_only():
    rng = np.random.default_rng(0)
    X = np.stack([rng.normal(0.5, 0.1, (5000, 3)), rng.lognormal(-3.5, 1.5, (5000, 3))], axis=-1).astype(np.float32)
    X[0, 0, 1] = 600.0
    s = ChannelScaler.fit(X)
    assert np.isnan(s.scale[0]) and np.isfinite(s.scale[1])
    Z = s.transform(X)
    assert np.abs(Z).max() <= 6.0 and abs(np.median(Z[..., 1])) < 0.5 and Z[..., 1].std() > 0.9


def test_trainer_learns_and_caches(tmp_path):
    rng = np.random.default_rng(0)
    n = 3000
    X = rng.normal(size=(n, STEPS, CH)).astype(np.float32)
    rt = 6 + X[:, -1, 0]
    gpu = np.where(X[:, -1, 1] > 0, np.exp(0.2 * X[:, -1, 2]), 0.0)
    gpu[:50] = np.nan
    gb = 1 + 0.5 * X[:, -1, 3]
    gb[:50] = np.nan
    y = np.stack([rt, gpu, gb], axis=1)
    tr, inner, va = np.arange(2400), np.arange(2000, 2400), np.arange(2400, n)
    t = Trainer((X,), y, tr, inner, va, np.full(len(va), 29.3), tmp_path, torch.device("cpu"))
    preds, meta = t.run("tcn", lambda: TCN(CH, 32, 3), 0, max_epochs=6, lr=3e-3, batch=128)
    const = constant_outputs(y[tr], np.zeros(len(tr)), np.zeros(len(va)))
    assert np.mean((preds["log_run_time"] - rt[va]) ** 2) < 0.7 * np.mean((const[:, 0] - rt[va]) ** 2)
    again, meta2 = t.run("tcn", lambda: TCN(CH, 32, 3), 0)
    assert meta == meta2 and all(np.array_equal(preds[k], again[k]) for k in TARGETS)
