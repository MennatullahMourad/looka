"""score_rldd on made-up RLDD v2 files and tiny untrained teachers (no real data)."""
from __future__ import annotations

import json

import numpy as np
import pytest

from ml.blink import score_rldd as sr


def fake_rldd(path, rng, n=120, with60=True):
    d = {"slot": np.arange(n, dtype=np.int32), "person": np.zeros(n, np.int16), "blink": np.full(n, 255, np.uint8),
         "status": np.zeros(n, np.uint8)}
    for k in ("ear_left", "ear_right", "bs_left", "bs_right", "pitch", "yaw", "iris_px",
              "look_down_left", "look_down_right", "iris_v_left", "iris_v_right"):
        d[k] = rng.normal(0.2, 0.05, n).astype(np.float16)
    d["iris_px"] = np.full(n, 20.0, np.float16)
    d["status"][:3] = 1  # no-face rows: dropped
    if with60:
        d["left60"] = rng.integers(0, 255, (n, 36, 60), dtype=np.uint8)
        d["right60"] = rng.integers(0, 255, (n, 36, 60), dtype=np.uint8)
    np.savez_compressed(path, **d)


def make_ckpts(root):
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    from ml.blink import teacher2 as t2
    from ml.blink import teacher3 as t3

    ck = root / "ml" / "checkpoints"
    ck.mkdir(parents=True)
    torch.save({"state_dict": t2.build_model(pretrained=False).state_dict()}, ck / "t2.pt")
    torch.save({"state_dict": t3.build_model().state_dict(), "features": [*t3.RAW, *t3.REL],
                "mu": np.zeros(t3.N_FEAT, np.float32), "sd": np.ones(t3.N_FEAT, np.float32)}, ck / "t3.pt")
    return ck


def test_scores_written_for_every_clip(tmp_path, monkeypatch):
    ck = make_ckpts(tmp_path)
    monkeypatch.setattr(sr, "ROOT", tmp_path)
    rng = np.random.default_rng(0)
    (tmp_path / "rldd" / "all").mkdir(parents=True)
    for name in ("01_0", "01_5"):
        fake_rldd(tmp_path / "rldd" / "all" / f"{name}.npz", rng)
    meta = sr.main(["--rldd", str(tmp_path / "rldd"), "--t2", str(ck / "t2.pt"), "--t3", str(ck / "t3.pt")])
    assert meta["overall"]["clips"] == 2 and meta["overall"]["rows"] == 2 * 117
    with np.load(tmp_path / "rldd" / "scores" / "01_0.npz") as z:
        assert len(z["p_t2"]) == len(z["p_t3"]) == len(z["look_down"]) == 117
        assert np.all((z["p_t2"] >= 0) & (z["p_t2"] <= 1)) and np.all((z["p_t3"] >= 0) & (z["p_t3"] <= 1))
    assert json.loads((tmp_path / "rldd" / "scores" / "scores_meta.json").read_text())["overall"]["clips"] == 2


def test_refuses_files_without_60x36_and_foreign_checkpoints(tmp_path, monkeypatch):
    ck = make_ckpts(tmp_path)
    monkeypatch.setattr(sr, "ROOT", tmp_path)
    (tmp_path / "rldd" / "all").mkdir(parents=True)
    fake_rldd(tmp_path / "rldd" / "all" / "01_0.npz", np.random.default_rng(1), with60=False)
    with pytest.raises(SystemExit):
        sr.main(["--rldd", str(tmp_path / "rldd"), "--t2", str(ck / "t2.pt"), "--t3", str(ck / "t3.pt")])
    other = tmp_path / "elsewhere.pt"
    other.write_bytes((ck / "t2.pt").read_bytes())
    with pytest.raises(SystemExit):
        sr.main(["--rldd", str(tmp_path / "rldd"), "--t2", str(other), "--t3", str(ck / "t3.pt")])
