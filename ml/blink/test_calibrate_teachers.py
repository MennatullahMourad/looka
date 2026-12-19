"""calibrate_teachers on made-up data (no real data)."""
from __future__ import annotations

import json

import numpy as np
import pytest

from ml.blink import calibrate_teachers as ct


def overconfident(rng, n=4000, rate=0.07):
    y = (rng.random(n) < rate).astype(np.int8)
    true_p = np.where(y == 1, rng.uniform(0.4, 0.95, n), rng.uniform(0.0, 0.2, n))
    raw = 1 / (1 + np.exp(-(3 * np.log(true_p / (1 - true_p + 1e-9) + 1e-9) + 2)))  # sharper and shifted up
    return np.clip(raw, 1e-4, 1 - 1e-4), y


@pytest.mark.parametrize("method", ["platt", "isotonic"])
def test_calibration_lowers_held_out_log_loss_and_keeps_order(method):
    rng = np.random.default_rng(0)
    p, y = overconfident(rng)
    clips = np.repeat(np.arange(40), 100).astype(str)
    raw = ct.scores_of(p, y)
    held = ct.two_fold_by_clip(clips, p, y, method)
    assert held["log_loss"] < raw["log_loss"] and held["ece"] < raw["ece"]
    cal = ct.fit(method, p, y)
    q = ct.apply_cal(cal, np.sort(p))
    assert np.all(np.diff(q) >= -1e-12)  # monotone: ranking (PR-AUC) unchanged
    assert abs(ct.apply_cal(cal, p).mean() - y.mean()) < 0.02
    json.dumps(cal)  # must be storable


def test_rldd_agreement_counts(tmp_path):
    d = tmp_path / "scores"
    d.mkdir()
    slot = np.arange(30, dtype=np.int32)
    a = np.zeros(30, np.float32); a[5:8] = 0.9; a[20:22] = 0.9
    b = np.zeros(30, np.float32); b[6:9] = 0.9
    np.savez(d / "x.npz", slot=slot, person=np.zeros(30, np.int16), p_t2=a, p_t3=b)
    ident = {"method": "platt", "a": 1.0, "b": 0.0}
    r = ct.rldd_agreement(d, ident, ident)
    assert r["rows"] == 30 and r["events_t2"] == 2 and r["events_t3"] == 1
    assert r["event_f1_t3_vs_t2"] == pytest.approx(2 / 3, abs=1e-3)
    assert r["blink_jaccard"] == pytest.approx(2 / 6, abs=1e-3)


def test_main_smoke(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    from ml.blink import test_score_rldd as tsr
    from ml.blink import test_teacher3 as tt3

    ck = tsr.make_ckpts(tmp_path)
    monkeypatch.setattr(ct, "ROOT", tmp_path)
    monkeypatch.setattr(ct.sr, "ROOT", tmp_path)
    rng = np.random.default_rng(3)
    tt3.write_split(tmp_path / "mpb", "val", 4, rng)
    (tmp_path / "rldd" / "scores").mkdir(parents=True)
    np.savez(tmp_path / "rldd" / "scores" / "01_0.npz", slot=np.arange(50, dtype=np.int32), person=np.zeros(50, np.int16),
             p_t2=rng.random(50).astype(np.float32), p_t3=rng.random(50).astype(np.float32))
    out = ct.main(["--mpeblink", str(tmp_path / "mpb"), "--rldd", str(tmp_path / "rldd"),
                   "--t2", str(ck / "t2.pt"), "--t3", str(ck / "t3.pt")])
    assert set(out["mpeblink_val"]) == {"teacher2", "teacher3"} and out["rldd_agreement"]["rows"] == 50
    saved = json.loads((tmp_path / "ml" / "checkpoints" / "teacher_calibration.json").read_text())
    assert saved["teacher2"]["method"] in ("platt", "isotonic")
