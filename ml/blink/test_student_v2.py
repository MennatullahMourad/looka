"""student_v2 on made-up data (no real data): causality of features and model, and a smoke run."""
from __future__ import annotations

import numpy as np
import pytest

from ml.blink import student_v2 as s2


def test_running_median_uses_past_only():
    rng = np.random.default_rng(0)
    x = rng.normal(size=1000)
    a = s2.running_median(x, w=50)
    y = x.copy()
    y[600:] = 99.0  # change the future
    b = s2.running_median(y, w=50)
    assert np.allclose(a[:600], b[:600])
    assert a[10] == pytest.approx(np.median(x[:11])) and a[500] == pytest.approx(np.median(x[451:501]))


def test_windows_stay_inside_the_run_and_target_position():
    lo = np.array([0, 0, 0, 0, 0, 5, 5, 5])
    hi = np.array([5, 5, 5, 5, 5, 8, 8, 8])
    w = s2.windows(np.array([0, 6]), lo, hi)
    assert w.shape == (2, s2.T)
    assert w[0, s2.TARGET] == 0 and w[1, s2.TARGET] == 6
    assert w[0].min() == 0 and w[0].max() <= 4 and w[1].min() == 5 and w[1].max() == 7


def test_receptive_field_is_31_frames():
    torch = pytest.importorskip("torch")
    net = s2.build_model().eval()
    c = torch.rand(1, s2.T, 2, 36, 60)
    f = torch.randn(1, s2.T, len(s2.FEATURES))
    av = torch.ones(1, s2.T, 2)
    c.requires_grad_(True)
    f.requires_grad_(True)
    p = net(c, f, av)
    assert p.shape == (1,) and 0 <= float(p) <= 1
    p.sum().backward()
    used_c = (c.grad.abs().sum((0, 2, 3, 4)) > 0).tolist()
    used_f = (f.grad.abs().sum((0, 2)) > 0).tolist()
    # receptive field 1 + 2*(1+2+4+8) = 31: frames 1..31 count, frame 0 does not
    assert used_c == used_f == [False] + [True] * (s2.T - 1)


def test_smoke_run(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    from ml.blink import test_score_rldd as tsr
    from ml.blink import test_teacher3 as tt3

    rng = np.random.default_rng(1)
    tt3.write_split(tmp_path / "mpb", "train", 3, rng)
    tt3.write_split(tmp_path / "mpb", "val", 2, rng)
    (tmp_path / "rldd" / "all").mkdir(parents=True)
    (tmp_path / "rldd" / "pseudo" / "ours").mkdir(parents=True)
    for n in ("01_0", "01_5"):
        tsr.fake_rldd(tmp_path / "rldd" / "all" / f"{n}.npz", rng)
        r = s2.sr.load_clip(tmp_path / "rldd" / "all" / f"{n}.npz")
        lab = np.where(rng.random(len(r["frame"])) < 0.1, 1, 0).astype(np.uint8)
        lab[:5] = 255
        np.savez(tmp_path / "rldd" / "pseudo" / "ours" / f"{n}.npz", slot=r["frame"], person=r["person"], label=lab,
                 soft=np.clip(lab.astype(np.float32) * 0.9 + 0.05, 0, 1))
    monkeypatch.setattr(s2, "ROOT", tmp_path)
    out = s2.main(["--run-id", "smoke", "--pseudo", "ours", "--mpeblink", str(tmp_path / "mpb"), "--rldd", str(tmp_path / "rldd"),
                   "--epochs", "1", "--per-source", "64", "--batch", "32", "--no-rtbene"])
    assert out["results"]["mpeblink_val"]["pr_auc"] > 0
    assert out["spec"]["frames_per_window"] == s2.T and out["spec"]["causal"]
    assert (tmp_path / "ml" / "checkpoints" / "smoke.pt").exists()
    out2 = s2.main(["--run-id", "smoke-base", "--pseudo", "ours", "--mpeblink", str(tmp_path / "mpb"), "--rldd", str(tmp_path / "rldd"),
                    "--per-source", "64", "--batch", "32", "--no-rtbene", "--size", "base", "--soft",
                    "--aug", "--ema", "0.99", "--pw", "sqrt", "--inner", "0.34", "--epochs", "2",
                    "--dense", "--jitter", "0.05", "--wd", "0.01", "--amp"])
    assert out2["size"] == "base" and out2["soft"] and out2["results"]["mpeblink_val"]["pr_auc"] > 0
    assert out2["chosen_epoch"] in (1, 2) and "pr_auc_inner" in out2["history"][0]
    assert (tmp_path / "ml" / "checkpoints" / "smoke-base.last.pt").exists()
    assert (tmp_path / "ml" / "checkpoints" / "smoke-base.best.pt").exists()
    z = np.load(tmp_path / "ml" / "runs" / "smoke-base.val_scores.npz")
    assert len(z["score"]) == len(z["blink"]) == len(z["clip"]) > 0


def test_augment_shape_and_range():
    torch = pytest.importorskip("torch")
    c = torch.rand(4, s2.T, 2, 36, 60)
    out = s2.augment(c.clone(), torch.Generator().manual_seed(0))
    assert out.shape == c.shape and float(out.min()) >= 0 and float(out.max()) <= 1 and not torch.allclose(out, c)


def test_sizes():
    pytest.importorskip("torch")
    n = {k: sum(p.numel() for p in s2.build_model(k, pretrained=False).parameters()) for k in s2.SIZES}
    assert n["small"] < 100_000 < 250_000 < n["base"] < 600_000


def test_jitter_windows_keep_target_and_run():
    rng = np.random.default_rng(0)
    lo = np.zeros(200, np.int64)
    hi = np.full(200, 200, np.int64)
    i = rng.integers(0, 200, 500)
    w = s2.windows(i, lo, hi, rng, 0.2)
    assert (w[:, s2.TARGET] == i).all() and w.min() >= 0 and w.max() <= 199
    assert (np.diff(w, axis=1) >= 0).all() and (np.diff(w, axis=1) <= 2).all()
    assert (s2.windows(i, lo, hi) == s2.windows(i, lo, hi, rng, 0.0)).all()


def test_last_step_equals_phone_output():
    torch = pytest.importorskip("torch")
    net = s2.build_model("base").eval()
    e = torch.rand(2, s2.T, net.E)
    f = torch.randn(2, s2.T, len(s2.FEATURES))
    av = torch.ones(2, s2.T, 2)
    with torch.no_grad():
        assert torch.allclose(net.temporal(e, f, av), net.temporal_all(e, f, av)[:, -1])


def test_eval_path_has_no_augmentation_or_jitter():
    """predict() (val and inner) must be deterministic: no augmentation, no frame jitter, no modality dropout."""
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(3)
    n = 80
    rows = {"clip": np.array(["val/1"] * n), "person": np.zeros(n, int), "frame": np.arange(n),
            "left60": rng.integers(0, 255, (n, 36, 60), dtype=np.uint8), "right60": rng.integers(0, 255, (n, 36, 60), dtype=np.uint8)}
    X = rng.normal(size=(n, len(s2.FEATURES))).astype(np.float32)
    net = s2.build_model("base")
    a, b = s2.predict(net, rows, X, "cpu"), s2.predict(net, rows, X, "cpu")
    assert np.array_equal(a, b)


def test_mnv3_branch_and_smoke(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    net = s2.build_model("mnv3", pretrained=False).eval()
    assert net.E == 256
    n = sum(p.numel() for p in net.parameters())
    assert 700_000 < n < 1_500_000
    with torch.no_grad():
        out = net(torch.rand(1, s2.T, 2, 36, 60), torch.randn(1, s2.T, len(s2.FEATURES)), torch.ones(1, s2.T, 2))
    assert out.shape == (1,) and 0 <= float(out) <= 1
    from ml.blink import test_score_rldd as tsr
    from ml.blink import test_teacher3 as tt3

    rng = np.random.default_rng(2)
    tt3.write_split(tmp_path / "mpb", "train", 3, rng)
    tt3.write_split(tmp_path / "mpb", "val", 2, rng)
    (tmp_path / "rldd" / "all").mkdir(parents=True)
    (tmp_path / "rldd" / "pseudo" / "ours").mkdir(parents=True)
    tsr.fake_rldd(tmp_path / "rldd" / "all" / "01_0.npz", rng)
    r = s2.sr.load_clip(tmp_path / "rldd" / "all" / "01_0.npz")
    lab = np.where(rng.random(len(r["frame"])) < 0.1, 1, 0).astype(np.uint8)
    np.savez(tmp_path / "rldd" / "pseudo" / "ours" / "01_0.npz", slot=r["frame"], person=r["person"], label=lab,
             soft=lab.astype(np.float32) * 0.9 + 0.05)
    monkeypatch.setattr(s2, "ROOT", tmp_path)
    out = s2.main(["--run-id", "smoke-mnv3", "--pseudo", "ours", "--mpeblink", str(tmp_path / "mpb"), "--rldd", str(tmp_path / "rldd"),
                   "--per-source", "32", "--batch", "16", "--no-rtbene", "--size", "mnv3", "--no-pretrained", "--soft",
                   "--dense", "--inner", "0.34", "--epochs", "1"])
    assert out["size"] == "mnv3" and out["results"]["mpeblink_val"]["pr_auc"] > 0
