"""teacher3 on made-up feature files (no real data)."""
from __future__ import annotations

import json

import numpy as np
import pytest

from ml.blink import teacher3 as t3


def fake_clip(rng, n=300, person=0, blink_every=25, base_ear=0.30):
    """One person's feature rows: blinks of 3 frames; during a blink bs goes up and EAR goes down (plus noise)."""
    y = np.zeros(n, np.uint8)
    for s in range(10, n - 3, blink_every):
        y[s:s + 3] = 1
    f16 = lambda v: np.asarray(v, np.float16)  # noqa: E731
    noise = lambda: rng.normal(0, 0.03, n)  # noqa: E731
    d = {"slot": np.arange(n, dtype=np.int32), "frame": np.arange(n, dtype=np.int32) * 2, "person": np.full(n, person, np.int16),
         "blink": y, "status": np.zeros(n, np.uint8),
         "ear_left": f16(base_ear - 0.2 * y + noise()), "ear_right": f16(base_ear - 0.2 * y + noise()),
         "bs_left": f16(0.1 + 0.6 * y + noise()), "bs_right": f16(0.1 + 0.6 * y + noise()),
         "pitch": f16(rng.normal(0, 5, n)), "yaw": f16(rng.normal(0, 5, n)), "iris_px": f16(np.full(n, 20.0)),
         "left60": np.zeros((n, 36, 60), np.uint8), "right60": np.zeros((n, 36, 60), np.uint8)}
    d["status"][:5] = 1  # a few no-face rows: must be dropped
    return d


def write_split(root, split, n_clips, rng, **kw):
    (root / split).mkdir(parents=True, exist_ok=True)
    for c in range(n_clips):
        np.savez_compressed(root / split / f"{split}{c}.npz", **fake_clip(rng, base_ear=0.25 + 0.02 * c, **kw))


def test_load_features_filters_sorts_and_refuses_test(tmp_path):
    rng = np.random.default_rng(0)
    write_split(tmp_path, "val", 2, rng)
    np.savez_compressed(tmp_path / "val" / "half.part.npz", **fake_clip(rng))  # unfinished file: ignored
    r = t3.load_features(tmp_path, "val")
    assert len(r["blink"]) == 2 * 295
    assert set(np.unique(r["clip"])) == {"val/val0", "val/val1"}
    assert (np.diff(r["frame"][r["clip"] == "val/val0"]) == 1).all()
    assert "left60" not in r and "left60" in t3.load_features(tmp_path, "val", with_crops=True)
    with pytest.raises(ValueError):
        t3.load_features(tmp_path, "test")


def test_relative_features_remove_person_median():
    n = 100
    rows = {"clip": np.array(["a"] * n + ["b"] * n), "person": np.zeros(2 * n, np.int16),
            "ear_left": np.r_[np.full(n, 0.3), np.full(n, 0.2)], "ear_right": np.r_[np.full(n, 0.3), np.full(n, 0.2)],
            "bs_left": np.full(2 * n, 0.1), "bs_right": np.full(2 * n, 0.1), "pitch": np.full(2 * n, np.nan),
            "yaw": np.zeros(2 * n), "iris_px": np.full(2 * n, 20.0)}
    X = t3.raw_features(rows)
    assert X.shape == (2 * n, t3.N_FEAT)
    assert np.allclose(X[:, len(t3.RAW):], 0.0)  # constant per person -> relative part is 0
    assert np.isnan(X[:, t3.RAW.index("pitch")]).all()
    mu, sd = t3.fit_norm(X)
    assert np.isfinite(t3.normalise(X, mu, sd)).all()  # missing values become 0


def test_model_shapes_with_padding():
    torch = pytest.importorskip("torch")
    net = t3.build_model()
    out = net(torch.zeros(3, 20, t3.N_FEAT), torch.tensor([20, 7, 1]))
    assert out.shape == (3, 20)


@pytest.mark.parametrize("select", ["last", "best"])
def test_main_learns_signal_and_writes_run(tmp_path, select, monkeypatch):
    pytest.importorskip("torch")
    rng = np.random.default_rng(1)
    write_split(tmp_path, "train", 6, rng)
    write_split(tmp_path, "val", 3, rng)
    monkeypatch.setattr(t3, "ROOT", tmp_path)
    out = t3.main(["--run-id", f"t3-smoke-{select}", "--mpeblink", str(tmp_path), "--epochs", "3", "--batch", "8",
                   "--select", select])
    res = out["results"]["mpeblink_val"]
    assert res["teacher3"]["pr_auc"] > 0.9  # easy synthetic signal
    assert len(out["history"]) == 3 and out["select"] == select
    saved = json.loads((tmp_path / "ml" / "runs" / f"t3-smoke-{select}.json").read_text())
    assert saved["select"] == select and (tmp_path / "ml" / "checkpoints" / f"t3-smoke-{select}.pt").exists()


def test_same_clip_number_in_train_and_val_is_allowed(tmp_path, monkeypatch):
    """MPEblink numbers clips per split (train/1 and val/1 are different videos): no false leakage stop."""
    pytest.importorskip("torch")
    rng = np.random.default_rng(2)
    write_split(tmp_path, "train", 2, rng)
    (tmp_path / "val").mkdir()
    np.savez_compressed(tmp_path / "val" / "train0.npz", **fake_clip(rng))
    monkeypatch.setattr(t3, "ROOT", tmp_path)
    out = t3.main(["--run-id", "t3-same-name", "--mpeblink", str(tmp_path), "--epochs", "1", "--batch", "8"])
    assert "teacher3" in out["results"]["mpeblink_val"]


def test_load_features_test_only_with_flag(tmp_path):
    (tmp_path / "test").mkdir()
    np.savez(tmp_path / "test" / "1.npz", status=np.zeros(3, np.int8), slot=np.arange(3), person=np.zeros(3, int),
             blink=np.array([0, 1, 0]), **{k: np.zeros(3, np.float32) for k in t3.RAW})
    with pytest.raises(ValueError):
        t3.load_features(tmp_path, "test")
    assert len(t3.load_features(tmp_path, "test", allow_test=True)["blink"]) == 3
