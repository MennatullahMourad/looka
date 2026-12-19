"""MRL loader + reflection model on SYNTHETIC images named like MRL (no MRL data needed)."""
import numpy as np
import pytest
from PIL import Image

from ml.quality import mrl_data as mr

torch = pytest.importorskip("torch")
from ml.quality import train_reflection as trr  # noqa: E402


def _make(root, subjects, n=40, seed=0):
    rng = np.random.default_rng(seed)
    for s in subjects:
        for i in range(n):
            refl = 2 if i % 4 == 0 else (1 if i % 4 == 1 else 0)
            img = rng.integers(40, 120, size=(48, 48), dtype=np.uint8)
            if refl == 2:
                img[10:30, 12:34] = 255  # a big white glare
            name = f"{s}_{i:05d}_0_{int(refl > 0)}_{i % 2}_{refl}_{i % 2}_01.png"
            Image.fromarray(img, "L").save(root / name)


@pytest.fixture
def mrl(tmp_path):
    root = tmp_path / "mrl" / "data" / "train" / "awake"  # the mirror's folders are ignored
    root.mkdir(parents=True)
    tr = sorted(mr.subjects_of("train"))[:3]
    va = sorted(mr.subjects_of("val"))[:2]
    te = sorted(mr.subjects_of("test"))[:1]
    _make(root, tr + va + te)
    return tmp_path / "mrl", tr, va, te


def test_parse_and_subject_split(mrl):
    root, tr, va, te = mrl
    assert mr.parse_name("s0001_01842_0_0_1_0_0_01.png")["reflections"] == "0"
    assert mr.parse_name("readme.png") is None
    d = mr.load_split(root, "train")
    assert set(np.unique(d["subject"])) == set(tr)
    assert d["x"].shape[1:] == (36, 60) and d["x"].dtype == np.uint8
    assert d["y"].sum() == 3 * 10  # one in four is a big reflection
    with pytest.raises(PermissionError):
        mr.load_split(root, "test")
    assert set(np.unique(mr.load_split(root, "test", allow_test=True)["subject"])) == set(te)


def test_cache_has_no_test_and_training_runs(mrl, tmp_path):
    root, *_ = mrl
    path = mr.cache(root, tmp_path / "c" / "mrl.npz")
    with np.load(path) as z:
        assert not any(k.startswith("test_") for k in z.files)
    res = trr.main(["--cache", str(path), "--run-id", "t-refl", "--epochs", "2", "--batch", "32",
                    "--runs-dir", str(tmp_path / "runs"), "--out-dir", str(tmp_path / "models")])
    assert res["rule_bright"]["pr_auc"] > 0.9  # synthetic glare is white: the rule finds it
    for name in ("rule_bright", "pixel_lr", "cnn"):
        assert 0 <= res[name]["pr_auc"] <= 1
    assert (tmp_path / "models" / "t-refl.pt").exists()
