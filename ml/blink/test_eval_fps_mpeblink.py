"""Thinning MPEblink to the phone frame rate + eval_fps_mpeblink on SYNTHETIC clips (no MPEblink, no Drive)."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from ml.blink import eval_fps_mpeblink as ev  # noqa: E402
from ml.blink import mpeblink_data as md  # noqa: E402
from ml.blink import train_mpeblink as tm  # noqa: E402
from ml.blink.test_train_mpeblink import _clip_file  # noqa: E402


def _rows(frames, clip="val/1", person=0):
    n = len(frames)
    return {"clip": np.full(n, clip), "person": np.full(n, person, np.int32),
            "frame": np.array(frames, np.int32), "blink": np.zeros(n, np.int8)}


def test_thin_25_to_15_picks_nearest_source_frames():
    out = md.thin_to_fps(_rows(range(25)), {"val/1": 25.0}, 15.0)
    # sample k -> round(k * 25 / 15): 0, 2 (1.67), 3 (3.33), 5, 7 (6.67), 8 (8.33), 10, ...
    assert out["frame_orig"].tolist() == [0, 2, 3, 5, 7, 8, 10, 12, 13, 15, 17, 18, 20, 22, 23]
    assert out["frame"].tolist() == list(range(15))  # renumbered: consecutive samples are consecutive


def test_thin_keeps_gaps_people_and_slow_clips():
    rows = _rows([0, 1, 3, 4, 5])  # frame 2 lost (MediaPipe found no face)
    out = md.thin_to_fps(rows, {"val/1": 25.0}, 15.0)
    assert out["frame_orig"].tolist() == [0, 3, 5] and out["frame"].tolist() == [0, 2, 3]  # sample 1 (frame 2) missing
    two = {k: np.concatenate([a, b]) for (k, a), b in zip(_rows([0, 1, 2]).items(), _rows([0, 1, 2], person=1).values())}
    out = md.thin_to_fps(two, {"val/1": 25.0}, 15.0)
    assert out["person"].tolist() == [0, 0, 1, 1] and out["frame_orig"].tolist() == [0, 2, 0, 2]
    slow = md.thin_to_fps(_rows(range(5)), {"val/1": 12.0}, 15.0)  # slower than the target: unchanged
    assert slow["frame"].tolist() == list(range(5))
    with pytest.raises(ValueError, match="no fps"):
        md.thin_to_fps(_rows(range(5)), {}, 15.0)


@pytest.fixture
def frames(tmp_path):
    rng = np.random.default_rng(1)
    for split, n in (("train", 4), ("val", 2), ("test", 1)):
        d = tmp_path / "frames" / split
        d.mkdir(parents=True)
        for c in range(n):
            _clip_file(d / f"{c + 1}.npz", rng, n_frames=90, persons=2 if c == 0 else 1, gap=10 if c == 1 else None)
    np.savez(tmp_path / "mediapipe_scores.npz", fps_clip=np.array(["val/1", "val/2", "test/1"]),
             fps_value=np.array([25.0, 24.0, 25.0]))
    return tmp_path / "frames"


def test_eval_reproduces_native_and_never_reads_test(frames, tmp_path, monkeypatch):
    res_train = tm.main(["--frames", str(frames), "--run-id", "t-k5", "--temporal", "5", "--epochs", "1", "--batch", "64",
                         "--runs-dir", str(tmp_path / "runs"), "--out-dir", str(tmp_path / "models")])
    seen = []
    real = md.load_split
    monkeypatch.setattr(md, "load_split", lambda d, split, **kw: seen.append(split) or real(d, split, **kw))
    res = ev.main(["--frames", str(frames), "--checkpoint", str(tmp_path / "models" / "t-k5.pt"), "--run-id", "t-fps",
                   "--bootstrap", "20", "--runs-dir", str(tmp_path / "runs")])
    assert seen == ["train", "val"]
    assert res["k"] == 5
    # native check: the same model on the same rows gives back the training script's PR-AUC
    assert res["native"]["cnn"]["pr_auc"] == pytest.approx(res_train["pr_auc"], abs=1e-6)
    assert res["native"]["rows"] == 90 * 2 + 89
    assert 0 < res["thinned"]["rows"] < res["native"]["rows"]
    for name in ("mediapipe", "mp_temporal", "cnn", "cnn_native_thr"):
        assert 0 <= res["thinned"][name]["pr_auc"] <= 1
        assert res["thinned"][name]["event"]["false_alarms_per_min"] >= 0
    with np.load(tmp_path / "models" / "scores_t-fps.npz") as z:
        assert "patches" not in z and len(z["score_cnn"]) == res["thinned"]["rows"]
        assert set(np.unique(z["split"])) == {"val"}
    with pytest.raises(FileExistsError):
        ev.main(["--frames", str(frames), "--checkpoint", str(tmp_path / "models" / "t-k5.pt"), "--run-id", "t-fps",
                 "--runs-dir", str(tmp_path / "runs")])


def test_thinning_curve_runs_and_native_matches(frames, tmp_path):
    from ml.blink import thinning_curve as tc

    tm.main(["--frames", str(frames), "--run-id", "t-k5c", "--temporal", "5", "--epochs", "1", "--batch", "64",
             "--runs-dir", str(tmp_path / "runs"), "--out-dir", str(tmp_path / "models")])
    res = tc.main(["--frames", str(frames), "--checkpoint", str(tmp_path / "models" / "t-k5c.pt"), "--run-id", "t-curve",
                   "--fps", "6", "15", "--min-sec", "1", "--runs-dir", str(tmp_path / "runs")])
    assert set(res) >= {"native", "6", "15"}
    assert res["6"]["rows"]["n"] < res["15"]["rows"]["n"] < res["native"]["rows"]["n"]
    for key in ("native", "6", "15"):
        for n in tc.METHODS:
            assert 0 <= res[key][n]["pr_auc"] <= 1
            assert res[key][n]["rate_mae"] >= 0
