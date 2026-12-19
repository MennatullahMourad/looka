"""The phone wrapper gives exactly the score of the training/scoring path (no ai-edge-torch needed)."""
import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from ml.blink import export_tflite as ex  # noqa: E402
from ml.blink.train_cnn import TinyBlinkCNN  # noqa: E402
from ml.blink.train_mpeblink import batch_input, predict_logits  # noqa: E402


def _ckpt(tmp_path, k=5, offset=math.log(11.0)):
    torch.manual_seed(0)
    cnn = TinyBlinkCNN(16, in_ch=2 * k)
    for m in cnn.modules():  # non-trivial BatchNorm statistics
        if isinstance(m, torch.nn.BatchNorm2d):
            m.running_mean.uniform_(-0.5, 0.5)
            m.running_var.uniform_(0.5, 2.0)
    path = tmp_path / "m.pt"
    torch.save({"state_dict": cnn.state_dict(), "width": 16, "in_ch": 2 * k, "temporal": k, "size": (60, 36),
                "threshold": 0.27, "logit_offset": offset}, path)
    return path


def test_wrapper_matches_training_path(tmp_path):
    k = 5
    model, ck = ex.load_phone_model(_ckpt(tmp_path, k))
    rng = np.random.default_rng(1)
    patches = rng.integers(0, 256, size=(40, 2, 36, 60), dtype=np.uint8)
    patches[3] = 7  # a flat patch: std clamp path
    nbr = np.clip(np.arange(40)[:, None] + np.arange(-2, 3)[None, :], 0, 39)
    logits = predict_logits(model.cnn, patches, nbr, torch.device("cpu"))
    expected = 1 / (1 + np.exp(-(logits.astype(np.float64) - ck["logit_offset"])))
    raw = patches[nbr].reshape(40, 2 * k, 36, 60).astype(np.float32)  # what the phone feeds: raw 0..255
    got = ex.reference_scores(model, raw)
    np.testing.assert_allclose(got, expected, atol=1e-5)
    # same channel layout as batch_input
    z = batch_input(patches, nbr, np.arange(2), torch.device("cpu")).numpy()
    assert z.shape == (2, 2 * k, 36, 60)


def test_export_runs_when_ai_edge_torch_is_installed(tmp_path):
    try:
        import litert_torch  # noqa: F401
    except ImportError:
        pytest.importorskip("ai_edge_torch")
    meta = ex.main(["--checkpoint", str(_ckpt(tmp_path)), "--n-check", "16", "--latency-runs", "5"])
    assert meta["checks"]["random_max_abs_diff"] < 1e-4
    assert (tmp_path / "m.tflite").exists() and (tmp_path / "m.json").exists()
