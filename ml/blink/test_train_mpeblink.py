"""train_mpeblink / mpeblink_data on SYNTHETIC clip files in the Colab format (no MPEblink, no Drive)."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from ml.blink import compare_mpeblink as cmp  # noqa: E402
from ml.blink import mpeblink_data as md  # noqa: E402
from ml.blink import train_mpeblink as tm  # noqa: E402


def _clip_file(path, rng, n_frames=60, persons=1, gap=None):
    """Open eye = bright band; blink frames (3 in every 15) = band missing. Status 1 at `gap`."""
    rows = [(f, p) for f in range(n_frames) for p in range(persons)]
    n = len(rows)
    status = np.zeros(n, np.uint8)
    if gap is not None:
        status[[i for i, (f, _) in enumerate(rows) if f == gap]] = 1
    blink = np.array([int(f % 15 in (6, 7, 8)) for f, _ in rows], np.uint8)
    img = np.full(n, -1, np.int32)
    ok = np.flatnonzero(status == 0)
    img[ok] = np.arange(len(ok))
    patches = rng.normal(110, 8, (len(ok), 36, 60, 3))
    patches[:, 12:24, 15:45, :] += 70 * (1 - blink[ok])[:, None, None, None]
    patches = np.clip(patches, 0, 255).astype(np.uint8)
    bs = np.where(status == 0, 0.2 + 0.3 * blink, np.nan).astype(np.float16)
    np.savez(path, left=patches, right=patches.copy(), frame=np.array([f for f, _ in rows], np.int32),
             person=np.array([p for _, p in rows], np.int16), blink=blink, status=status,
             inside=np.ones(n, np.uint8), iou=np.ones(n, np.float16), img=img,
             eye_w_left=np.full(n, 40, np.float16), eye_w_right=np.full(n, 30, np.float16),
             bs_blink_left=bs, bs_blink_right=bs)


@pytest.fixture
def frames(tmp_path):
    rng = np.random.default_rng(0)
    for split, n in (("train", 4), ("val", 2), ("test", 1)):
        d = tmp_path / "frames" / split
        d.mkdir(parents=True)
        for c in range(n):
            _clip_file(d / f"{c + 1}.npz", rng, persons=2 if c == 0 else 1, gap=10 if c == 1 else None)
    return tmp_path / "frames"


def test_load_split_keeps_status0_sorted_and_gray(frames):
    va = md.load_split(frames, "val", log=lambda *_: None)
    assert va["patches"].shape[1:] == (2, 36, 60) and va["patches"].dtype == np.uint8
    assert len(va["blink"]) == 60 * 2 + 59  # clip 2 lost frame 10
    key = list(zip(va["clip"], va["person"], va["frame"]))
    assert key == sorted(key)
    assert (va["eye_w_min"] == 30).all()


def test_neighbor_index_stays_inside_runs(frames):
    va = md.load_split(frames, "val", log=lambda *_: None)
    nbr = md.neighbor_index(va, 5)
    for i, row in enumerate(nbr):
        assert (va["clip"][row] == va["clip"][i]).all() and (va["person"][row] == va["person"][i]).all()
        assert (np.abs(va["frame"][row] - va["frame"][i]) <= 2).all()
    # clip 2, frame 9: frame 10 is missing -> right side repeats frame 9
    i = np.flatnonzero((va["clip"] == "val/2") & (va["frame"] == 9))[0]
    assert va["frame"][nbr[i]].tolist() == [7, 8, 9, 9, 9]
    assert (md.neighbor_index(va, 1)[:, 0] == np.arange(len(va["blink"]))).all()
    with pytest.raises(ValueError):
        md.neighbor_index(va, 4)


def test_end_to_end_smoke_and_compare(frames, tmp_path):
    res = tm.main(["--frames", str(frames), "--run-id", "t-k3", "--temporal", "3", "--epochs", "2", "--batch", "64",
                   "--runs-dir", str(tmp_path / "runs"), "--out-dir", str(tmp_path / "out"), "--commit", "abc1234"])
    assert 0 <= res["pr_auc"] <= 1
    ck = torch.load(tmp_path / "out" / "t-k3.pt", weights_only=False)
    assert ck["in_ch"] == 6 and ck["temporal"] == 3
    scores = tmp_path / "out" / "cnn_scores_t-k3.npz"
    r = cmp.run(scores, None, final=False, min_eye_px=20, n_boot=20)  # the comparison script reads it as is
    assert r["val"]["rows"] == 60 * 2 + 59
    with np.load(scores) as z:
        assert "patches" not in z and set(np.unique(z["split"])) == {"val"}  # no images, no test rows


def test_test_split_is_never_read(frames, monkeypatch):
    seen = []
    real = md.load_split
    monkeypatch.setattr(md, "load_split", lambda d, split, **kw: seen.append(split) or real(d, split, **kw))
    tm.main(["--frames", str(frames), "--run-id", "t-gate", "--epochs", "1", "--batch", "64",
             "--runs-dir", str(frames.parent / "r"), "--out-dir", str(frames.parent / "o")])
    assert seen == ["train", "val"]


def test_temporal_mediapipe_baseline_same_rows(frames, tmp_path):
    from ml.blink import baseline_mediapipe_temporal as bt

    tm.main(["--frames", str(frames), "--run-id", "t-k5", "--temporal", "5", "--epochs", "1", "--batch", "64",
             "--runs-dir", str(tmp_path / "runs"), "--out-dir", str(tmp_path / "out")])
    res = bt.main(["--frames", str(frames), "--cnn-scores", str(tmp_path / "out" / "cnn_scores_t-k5.npz"),
                   "--run-id", "t-mpt", "--runs-dir", str(tmp_path / "runs"), "--bootstrap", "20"])
    # the synthetic blendshape score is 0.2 / 0.5 -> a perfect separation for the logistic baseline
    assert res["mp_temporal"]["pr_auc"] > 0.99
    lo, hi = res["diff_cnn_minus_mp_temporal"]["ci95"]
    assert lo <= hi


def test_temporal_features_and_rows_check(frames, tmp_path):
    from ml.blink import baseline_mediapipe_temporal as bt

    va = md.load_split(frames, "val", patches=False, log=lambda *_: None)
    assert "patches" not in va
    x = bt.features(va, 5)
    assert x.shape == (len(va["blink"]), 20)
    # wrong file (different rows) must be refused
    bad = tmp_path / "bad.npz"
    np.savez(bad, **{k: v[:-1] for k, v in va.items()}, cnn_score=np.zeros(len(va["blink"]) - 1, np.float32))
    with pytest.raises(ValueError, match="rows differ"):
        bt.main(["--frames", str(frames), "--cnn-scores", str(bad), "--run-id", "t-bad", "--runs-dir", str(tmp_path / "r")])
