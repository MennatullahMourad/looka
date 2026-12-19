import numpy as np
import pytest

from ml.blink import baseline_mediapipe as bm


def _write(path, rows, fps=None):
    cols = {k: np.array([r[i] for r in rows]) for i, k in enumerate(bm.REQUIRED)}
    cols["split"] = cols["split"].astype(str)
    cols["clip"] = cols["clip"].astype(str)
    cols["bs_left"] = cols["bs_left"].astype(np.float16)
    cols["bs_right"] = cols["bs_right"].astype(np.float16)
    if fps:
        cols["fps_clip"] = np.array(list(fps), dtype=str)
        cols["fps_value"] = np.array(list(fps.values()), dtype=np.float32)
    np.savez_compressed(path, **cols)


def _clip(split, clip, labels, scores, start=0, eye=40.0):
    return [(split, clip, 0, start + i, y, s, s, eye) for i, (y, s) in enumerate(zip(labels, scores))]


def test_sequences_break_at_missing_frames_and_between_people():
    clip = np.array(["a", "a", "a", "a", "b"])
    person = np.array([0, 0, 0, 1, 0])
    frame = np.array([0, 1, 3, 0, 0])
    runs = [sorted(r.tolist()) for r in bm.sequences(clip, person, frame)]
    assert runs == [[0, 1], [2], [3], [4]]


def test_threshold_comes_from_val_and_test_needs_final(tmp_path):
    val = _clip("val", "v1", [0, 0, 1, 1, 0, 0], [0.1, 0.2, 0.8, 0.9, 0.2, 0.1])
    # test scores are shifted: a threshold tuned on test would differ
    test = _clip("test", "t1", [0, 1, 1, 0], [0.5, 0.6, 0.65, 0.55])
    p = tmp_path / "s.npz"
    _write(p, val + test, fps={"v1": 30.0, "t1": 30.0})

    r = bm.run(p, "x", final=False, min_eye_px=20, save=False)
    assert "test" not in r
    assert r["val"]["frame"]["f1"] == 1.0
    assert 0.2 < r["threshold"] <= 0.8
    assert r["val"]["event"]["tp"] == 1 and r["val"]["event"]["fp"] == 0
    assert "false_alarms_per_min" in r["val"]["event"]

    r2 = bm.run(p, "x", final=True, min_eye_px=20, save=False)
    assert r2["threshold"] == r["threshold"]  # unchanged by test
    assert r2["test"]["frame"]["tp"] == 0  # test scores all under the val threshold


def test_small_eye_filter_and_missing_fps(tmp_path):
    rows = _clip("val", "v1", [0, 1, 1, 0], [0.1, 0.9, 0.9, 0.1], eye=40.0) + _clip(
        "val", "v2", [0, 1, 0], [0.1, 0.9, 0.1], eye=10.0
    )
    p = tmp_path / "s.npz"
    _write(p, rows)
    r = bm.run(p, "x", final=False, min_eye_px=20, save=False)
    assert r["val"]["rows"] == 7
    assert r["val_eye20px"]["rows"] == 4
    assert "false_alarms_per_min" not in r["val"]["event"]  # no fps -> not guessed


def test_rejects_broken_files(tmp_path):
    p = tmp_path / "bad.npz"
    np.savez(p, blink=np.array([0, 1]))
    with pytest.raises(ValueError, match="missing columns"):
        bm.load_scores(p)
    with pytest.raises(ValueError, match="NaN"):
        bm.blink_score(np.array([0.1, np.nan]), np.array([0.1, 0.2]))


def test_needs_val_rows(tmp_path):
    p = tmp_path / "s.npz"
    _write(p, _clip("test", "t1", [0, 1], [0.1, 0.9]))
    with pytest.raises(ValueError, match="no val rows"):
        bm.run(p, "x", final=True, min_eye_px=20, save=False)


def test_lag_scan_finds_a_shifted_signal():
    # the score rises 2 frames AFTER the labelled blink -> best lag is +2
    labels = [0] * 10 + [1, 1, 1] + [0] * 10 + [1, 1, 1] + [0] * 10
    scores = [0.1] * 12 + [0.9, 0.9, 0.9] + [0.1] * 10 + [0.9, 0.9, 0.9] + [0.1] * 11
    scores = scores[: len(labels)]
    rows = [("val", "v1", 0, i, y, s, s, 40.0) for i, (y, s) in enumerate(zip(labels, scores))]
    cols = {k: np.array([r[i] for r in rows]) for i, k in enumerate(bm.REQUIRED)}
    res = bm.lag_scan(cols, range(-3, 4))
    assert max(res, key=res.get) == 2
    assert res[2] == 1.0
