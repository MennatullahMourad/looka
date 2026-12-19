"""baselines_v2 on made-up processed clips (no real data, no models)."""
from __future__ import annotations

import numpy as np
import pytest

from ml.blink import baselines_v2 as bv


def _clip(path, n=600, blinks=range(20, 600, 60), seed=0):
    rng = np.random.default_rng(seed)
    y = np.zeros(n, np.uint8)
    for b in blinks:
        y[b:b + 3] = 1
    bs = np.where(y == 1, 0.8, 0.1) + rng.normal(0, 0.03, n)
    ear = np.where(y == 1, 0.08, 0.30) + rng.normal(0, 0.01, n)
    status = np.zeros(n, np.uint8)
    if n > 300:
        status[300] = 1  # one lost face: a gap
    np.savez(path, slot=np.arange(n, dtype=np.int32), person=np.zeros(n, np.int16), blink=y, status=status,
             ear_left=ear.astype(np.float16), ear_right=ear.astype(np.float16), bs_left=bs.astype(np.float16),
             bs_right=bs.astype(np.float16), left60=np.zeros((n, 36, 60), np.uint8), right60=np.zeros((n, 36, 60), np.uint8),
             left64=np.zeros((n, 64, 64, 3), np.uint8), right64=np.zeros((n, 64, 64, 3), np.uint8))


@pytest.fixture()
def processed(tmp_path):
    for split in ("train", "val"):
        (tmp_path / split).mkdir()
        for i in range(2):
            _clip(tmp_path / split / f"{i + 1}.npz", seed=i + (10 if split == "val" else 0))
    return tmp_path


def test_table_on_clean_signals(processed):
    res = bv.main(["--processed", str(processed), "--min-sec", "20"])["mpeblink_val"]
    assert res["always_open"]["bal_acc"] == 0.5 and res["always_open"]["event_f1"] == 0.0
    for name in ("blendshape", "ear"):
        r = res[name]
        assert r["pr_auc"] > 0.99 and r["bal_acc"] > 0.99 and r["event_f1"] > 0.99
        assert r["rate_mae"] < 0.5 and r["tracks"] == 2


def test_runs_break_at_gaps_and_refuse_test(processed):
    rows = bv.load_processed(processed, "val")
    assert len(rows["blink"]) == 2 * 599  # the status-1 row is dropped
    assert len(bv.runs(rows)) == 4  # each clip splits at the gap
    with pytest.raises(ValueError, match="refused"):
        bv.load_processed(processed, "test")


def test_jpeg_stored_crops_load_and_decode(tmp_path):
    pytest.importorskip("cv2")
    from ml.common import blink_features as bf

    (tmp_path / "val").mkdir()
    _clip(tmp_path / "val" / "1.npz", n=50)
    z = dict(np.load(tmp_path / "val" / "1.npz"))
    for side, v in (("left", 40), ("right", 200)):
        crops = [np.full((64, 64, 3), v, np.uint8)] * 50
        z[f"jpg_{side}"], z[f"jpg_{side}_off"] = bf.jpeg_pack(crops)
        del z[f"{side}64"]
    np.savez(tmp_path / "val" / "1.npz", **z)
    rows = bv.load_processed(tmp_path, "val")
    assert "left64" not in rows and len(rows["jpg_left"]) == 50
    c = bv.crops64(rows, "right", np.arange(3))
    assert c.shape == (3, 64, 64, 3) and abs(int(c[0, 32, 32, 0]) - 200) <= 3


def test_missing_external_package_is_reported_not_fatal(processed):
    res = bv.main(["--processed", str(processed), "--external", "no-such-model"])["mpeblink_val"]
    assert "error" in res["ext_no-such-model"] or "error" in res.get("ext_no_such_model", {})
    assert "pr_auc" in res["blendshape"]
