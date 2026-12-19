"""Checks of train_cnn.py on SYNTHETIC patches (no RT-BENE needed). Skipped if torch is missing."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from ml.blink import train_cnn as tc  # noqa: E402


def _fake(n, seed, blink_share=0.1, h=18, w=30):
    """Open eye = bright band in the middle; blink = band missing. Plus noise."""
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < blink_share).astype(int)
    base = rng.normal(100, 10, (n, h, w))
    band = np.zeros((h, w))
    band[h // 3 : 2 * h // 3, w // 4 : 3 * w // 4] = 60
    imgs = base + band * (1 - y)[:, None, None]
    img = np.clip(imgs, 0, 255).astype(np.uint8)
    return img, img.copy(), y


def test_model_shape_and_size():
    model = tc.TinyBlinkCNN()
    out = model(torch.zeros(4, 2, 36, 60))
    assert out.shape == (4,)
    assert tc.count_params(model) < 50_000  # small enough for the phone


def test_to_input_zscores_each_patch():
    left = np.full((2, 18, 30), 200, np.uint8)
    right = np.arange(2 * 18 * 30, dtype=np.uint8).reshape(2, 18, 30)
    x = tc.to_input(left, right)
    assert x.shape == (2, 2, 18, 30) and x.dtype == np.float32
    assert np.allclose(x[:, 0], 0)  # constant patch -> zeros
    assert np.allclose(x[:, 1].mean(axis=(1, 2)), 0, atol=1e-5)


def test_learns_an_easy_synthetic_task_and_is_deterministic():
    l_tr, r_tr, y_tr = _fake(800, 0)
    l_va, r_va, y_va = _fake(300, 1)
    x_tr, x_va = tc.to_input(l_tr, r_tr), tc.to_input(l_va, r_va)
    dev = torch.device("cpu")
    m1, info = tc.train(x_tr, y_tr, x_va, y_va, epochs=3, batch=64, device=dev, log=lambda *_: None)
    s1 = tc.predict(m1, x_va, dev)
    assert info["best_epoch"] >= 1
    assert tc.m.average_precision(y_va, s1) > 0.9
    m2, _ = tc.train(x_tr, y_tr, x_va, y_va, epochs=3, batch=64, device=dev, log=lambda *_: None)
    assert np.allclose(s1, tc.predict(m2, x_va, dev), atol=1e-5)  # same seed -> same result


def test_evaluate_reports_per_subject():
    y = np.array([0, 1, 0, 1])
    score = np.array([0.1, 0.9, 0.2, 0.3])
    res = tc.evaluate(y, score, np.array(["a", "a", "b", "b"]), threshold=0.5)
    assert res["per_subject_f1"] == {"a": 1.0, "b": 0.0}
    assert res["tp"] == 1 and res["fn"] == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
def test_augment_runs_on_cuda():
    gen = torch.Generator(device="cpu").manual_seed(0)
    x = torch.zeros(4, 2, 18, 30, device="cuda")
    assert tc.augment(x, gen).device.type == "cuda"


def test_augment_uses_the_cpu_generator_for_any_device():
    x = torch.zeros(3, 2, 18, 30)
    a = tc.augment(x, torch.Generator(device="cpu").manual_seed(1))
    b = tc.augment(x, torch.Generator(device="cpu").manual_seed(1))
    assert torch.equal(a, b)
