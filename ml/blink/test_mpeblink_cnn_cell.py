"""The Colab scoring cell must preprocess and run the model EXACTLY like training, and the comparison
script must use the same rows and thresholds as intended. Synthetic data only (no MPEblink, no Drive)."""
import importlib.util
import io
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from PIL import Image  # noqa: E402

from ml.blink import compare_mpeblink as cmp  # noqa: E402
from ml.blink import train_cnn as tc  # noqa: E402
from ml.common import rt_bene  # noqa: E402

CELL = Path(__file__).resolve().parents[1] / "notebooks" / "mpeblink_cnn_scores_colab.py"


def _cell():
    spec = importlib.util.spec_from_file_location("mpeblink_cnn_cell", CELL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # __name__ != "__main__": main() (Drive) does not run
    return mod


def test_cell_model_is_the_training_model():
    cell = _cell()
    torch.manual_seed(0)
    a = tc.TinyBlinkCNN(16)
    b = cell.TinyBlinkCNN(16)
    b.load_state_dict(a.state_dict())  # raises if any layer name / shape differs
    a.eval(), b.eval()
    x = torch.randn(5, 2, 36, 60)
    assert torch.allclose(a(x), b(x))


def test_cell_gray_matches_the_rt_bene_loader():
    """RT-BENE patches are PNG RGB decoded by rt_bene._decode; MPEblink patches are RGB arrays."""
    cell = _cell()
    rng = np.random.default_rng(0)
    rgb = rng.integers(0, 256, (3, 36, 60, 3), dtype=np.uint8)
    for size in [(60, 36), (30, 18)]:
        expected = []
        for patch in rgb:
            buf = io.BytesIO()
            Image.fromarray(patch, "RGB").save(buf, format="PNG")
            expected.append(rt_bene._decode(buf.getvalue(), size))
        assert np.array_equal(cell.to_gray(rgb, size), np.stack(expected))
    g = cell.to_gray(rgb, (60, 36))
    assert np.allclose(cell.to_input(g, g), tc.to_input(g, g))


def test_clip_rows_uses_img_index_and_status():
    cell = _cell()
    model = tc.TinyBlinkCNN(16).eval()
    n_patch = 2
    rng = np.random.default_rng(1)
    z = {
        "status": np.array([0, 1, 0, 2], np.uint8),
        "img": np.array([1, -1, 0, -1], np.int32),  # rows point to patches out of order on purpose
        "left": rng.integers(0, 256, (n_patch, 36, 60, 3), dtype=np.uint8),
        "right": rng.integers(0, 256, (n_patch, 36, 60, 3), dtype=np.uint8),
        "person": np.array([0, 0, 1, 1], np.int16), "frame": np.array([5, 5, 6, 6], np.int32),
        "blink": np.array([1, 0, 0, 0], np.uint8),
        "bs_blink_left": np.array([0.5, np.nan, 0.1, np.nan], np.float16),
        "bs_blink_right": np.array([0.4, np.nan, 0.2, np.nan], np.float16),
        "eye_w_left": np.array([30, 0, 40, 0], np.float16), "eye_w_right": np.array([25, 0, 50, 0], np.float16),
    }
    rows = cell.clip_rows(z, "val", "7", model, (60, 36), torch.device("cpu"))
    assert rows["frame"].tolist() == [5, 6] and rows["clip"].tolist() == ["val/7", "val/7"]
    assert rows["eye_w_min"].tolist() == [25, 40]
    # row 0 must be scored with patch 1, row 2 with patch 0
    g = lambda a: cell.to_gray(a, (60, 36))  # noqa: E731
    want = cell.score(model, cell.to_input(g(z["left"][[1, 0]]), g(z["right"][[1, 0]])), torch.device("cpu"))
    assert np.allclose(rows["cnn_score"], want)
    z["img"][0] = -1
    with pytest.raises(ValueError, match="no patch"):
        cell.clip_rows(z, "val", "7", model, (60, 36), torch.device("cpu"))


def _scores_file(path, with_test=False):
    rng = np.random.default_rng(2)
    split, clip, person, frame, y, bs, cnn, ew = [], [], [], [], [], [], [], []
    for s, nclips in [("val", 6)] + ([("test", 3)] if with_test else []):
        for c in range(nclips):
            for f in range(60):
                b = int(f % 20 in (5, 6, 7))
                split.append(s); clip.append(f"{s}/{c}"); person.append(0); frame.append(f); y.append(b)
                bs.append(0.3 + 0.2 * b + rng.normal(0, 0.15))
                cnn.append(min(1, max(0, 0.2 + 0.6 * b + rng.normal(0, 0.1))))
                ew.append(30.0 if c % 2 else 10.0)
    np.savez(path, split=np.array(split), clip=np.array(clip), person=np.array(person), frame=np.array(frame),
             blink=np.array(y), bs_left=np.array(bs, np.float16), bs_right=np.array(bs, np.float16),
             eye_w_min=np.array(ew), cnn_score=np.array(cnn, np.float32), rtbene_threshold=np.array([0.99]),
             fps_clip=np.array([f"val/{c}" for c in range(6)]), fps_value=np.full(6, 24.0, np.float32))


def test_compare_same_rows_thresholds_and_test_gate(tmp_path):
    p = tmp_path / "s.npz"
    _scores_file(p)
    r = cmp.run(p, None, final=False, min_eye_px=20, n_boot=50)
    assert "test" not in r
    v = r["val"]
    assert v["rows"] == 6 * 60 and v["clips"] == 6
    assert v["pr_auc"]["cnn"] > v["pr_auc"]["mediapipe"]  # cnn is the cleaner score here
    lo, hi = v["pr_auc"]["diff_ci95"]
    assert lo <= v["pr_auc"]["diff_cnn_minus_mp"] <= hi
    assert v["cnn_rtbene_thr"]["threshold"] == 0.99  # taken from the checkpoint, not tuned
    assert r["val_eye20px"]["rows"] == 3 * 60
    assert "false_alarms_per_min" in v["mediapipe"]["event"]
    with pytest.raises(ValueError, match="no test rows"):
        cmp.run(p, None, final=True, min_eye_px=20, n_boot=10)


def test_compare_final_keeps_val_thresholds(tmp_path):
    p = tmp_path / "s.npz"
    _scores_file(p, with_test=True)
    a = cmp.run(p, None, final=False, min_eye_px=20, n_boot=0)
    b = cmp.run(p, None, final=True, min_eye_px=20, n_boot=0)
    assert a["thresholds"] == b["thresholds"]
    assert b["test"]["cnn_val_thr"]["threshold"] == a["thresholds"]["cnn_val"]


def test_rejects_the_mediapipe_only_file(tmp_path):
    p = tmp_path / "mp.npz"
    np.savez(p, **{k: np.zeros(2) for k in ("split", "clip", "person", "frame", "blink", "bs_left", "bs_right", "eye_w_min")})
    with pytest.raises(ValueError, match="no cnn_score"):
        cmp.load(p)
