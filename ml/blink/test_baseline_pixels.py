"""Tests for ml/blink/baseline_pixels.py. Real RT-BENE data is not used: the end-to-end test runs on
the made-up dataset from ml/conftest.py, so it checks the plumbing, not any real result.

Run from the repo root:  python -m pytest ml/blink/test_baseline_pixels.py -v
"""
from __future__ import annotations

import json

import numpy as np
import pytest
from scipy.optimize import check_grad

from ml.blink import baseline_pixels as bp
from ml.common import rt_bene


# --------------------------------------------------------------------- features
def test_patch_features_zscore_per_patch():
    rng = np.random.default_rng(0)
    left = rng.integers(0, 256, size=(5, 18, 30), dtype=np.uint8)
    right = rng.integers(0, 256, size=(5, 18, 30), dtype=np.uint8)
    X = bp.patch_features(left, right)
    assert X.shape == (5, 2 * 18 * 30) and X.dtype == np.float32
    half = 18 * 30
    for part in (X[:, :half], X[:, half:]):
        assert np.allclose(part.mean(axis=1), 0, atol=1e-4)
        assert np.allclose(part.std(axis=1), 1, atol=1e-3)


def test_patch_features_brightness_and_contrast_do_not_matter():
    rng = np.random.default_rng(1)
    base = rng.integers(40, 120, size=(3, 18, 30)).astype(np.float32)
    brighter = np.clip(base * 1.5 + 30, 0, 255)             # same picture, other lighting
    a = bp.patch_features(base.astype(np.uint8), base.astype(np.uint8))
    b = bp.patch_features(brighter.astype(np.uint8), brighter.astype(np.uint8))
    assert np.abs(a - b).max() < 0.1                        # only uint8 rounding differs


def test_constant_patch_gives_zeros_not_nan():
    flat = np.full((2, 18, 30), 120, dtype=np.uint8)
    X = bp.patch_features(flat, flat)
    assert np.isfinite(X).all() and not X.any()


# ------------------------------------------------------------ logistic regression
def _blobs(seed=0, n=400, pos_share=0.05, d=6, gap=3.0):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < pos_share).astype(np.int8)
    y[:3] = 1                                                # make sure both classes exist
    X = rng.normal(size=(n, d))
    X[:, 0] += gap * (2 * y - 1) / 2
    return X, y


def test_objective_gradient_is_correct():
    X, y = _blobs(d=5)
    f = bp.logreg_objective(X, y, l2=0.1)
    theta = np.random.default_rng(2).normal(size=X.shape[1] + 1)
    err = check_grad(lambda t: f(t)[0], lambda t: f(t)[1], theta)
    assert err < 1e-5


def test_fit_logreg_finds_the_separation_and_balances_classes():
    X, y = _blobs(pos_share=0.05)                           # only ~5 % positives
    w, b = bp.fit_logreg(X, y, l2=1e-3)
    pred = bp.predict_score(X, w, b) >= 0.5
    assert pred[y == 1].mean() > 0.9                        # minority class is not ignored
    assert (~pred[y == 0]).mean() > 0.9
    assert abs(w[0]) == np.abs(w).max()                     # the informative feature dominates


def test_fit_logreg_needs_both_classes():
    X = np.zeros((4, 2))
    with pytest.raises(ValueError, match="both classes"):
        bp.fit_logreg(X, np.zeros(4, dtype=np.int8), l2=0.1)


def test_float32_features_work():
    X, y = _blobs()
    w, b = bp.fit_logreg(X.astype(np.float32), y, l2=1e-3)
    assert w.dtype == np.float32
    assert bp.predict_score(X.astype(np.float32), w, b).dtype == np.float64


# --------------------------------------------------------------- the three baselines
def test_floor_baselines_are_hand_computed():
    X_tr, y_tr = _blobs(seed=3)
    X_va = np.random.default_rng(4).normal(size=(10, X_tr.shape[1]))
    y_va = np.array([1, 0, 0, 0, 0, 0, 0, 0, 0, 0], dtype=np.int8)       # p = 0.1
    subject = np.array(["a"] * 5 + ["b"] * 5)
    res = bp.evaluate_baselines(X_tr, y_tr, X_va, y_va, subject, l2_grid=(1e-3,))
    ao, ab = res["always_open"], res["always_blink"]
    assert (ao["f1"], ao["precision"], ao["recall"]) == (0.0, 0.0, 0.0)
    assert ab["recall"] == 1.0
    assert ab["precision"] == pytest.approx(0.1)
    assert ab["f1"] == pytest.approx(2 * 0.1 / 1.1)                      # 2p / (1 + p)
    assert ao["pr_auc"] == ab["pr_auc"] == pytest.approx(0.1)            # constant score -> PR-AUC = p
    assert set(res["pixel_lr_per_subject_f1"]) == {"a", "b"}


def test_l2_and_threshold_are_chosen_on_the_validation_part():
    from ml.common import metrics as m

    X_tr, y_tr = _blobs(seed=5, n=600, pos_share=0.15, gap=1.2)       # overlapping classes: not trivial
    X_va, y_va = _blobs(seed=6, n=600, pos_share=0.15, gap=1.2)
    grid = (1e-4, 1e-2, 1.0)
    res = bp.evaluate_baselines(X_tr, y_tr, X_va, y_va, np.array(["a"] * 600), l2_grid=grid)
    lr = res["pixel_lr"]
    aps = lr["l2_grid_pr_auc"]
    assert set(aps) == {str(g) for g in grid}
    assert lr["l2"] == max(grid, key=lambda g: aps[str(g)])           # best PR-AUC on validation wins
    # the reported F1 is the best F1 any threshold can reach on the validation scores
    w, b = bp.fit_logreg(X_tr, y_tr, l2=lr["l2"])
    score = bp.predict_score(X_va, w, b)
    brute = max(m.frame_metrics(y_va, (score >= t).astype(int))["f1"] for t in np.unique(score))
    assert lr["f1"] == pytest.approx(brute)
    assert lr["f1"] > m.frame_metrics(y_va, (score >= 0.5).astype(int))["f1"] - 1e-12


# -------------------------------------------------------------------- end to end
def test_main_on_the_fake_dataset(fake_rt_bene, tmp_path, monkeypatch, capsys):
    data, _ = fake_rt_bene
    requested = []
    real_load = rt_bene.load_patches

    def spy(data_dir, folds, **kw):
        requested.append(tuple(folds))
        return real_load(data_dir, folds, **kw)

    monkeypatch.setattr(bp.rt_bene, "load_patches", spy)
    runs = tmp_path / "runs"
    res = bp.main(["--data", str(data), "--runs-dir", str(runs), "--run-id", "test-001", "--l2", "0.001", "--max-iter", "100"])

    assert requested == [(0, 1), (2,)]                       # fold 3 was never requested
    # fold 2 of the fake data = s005: 12 blink + 20 open -> p = 0.375, always_blink F1 = 2p/(1+p)
    assert res["always_blink"]["precision"] == pytest.approx(0.375)
    assert res["always_blink"]["f1"] == pytest.approx(0.75 / 1.375)
    # open blob vs no blob is trivially separable: this checks the plumbing, not a real result
    assert res["pixel_lr"]["f1"] > 0.95 and res["pixel_lr"]["pr_auc"] > 0.95

    saved = json.loads((runs / "test-001.json").read_text())
    assert saved["config"]["train_folds"] == [0, 1] and saved["config"]["val_folds"] == [2]
    assert saved["config"]["train_frames"] == 128 and saved["config"]["val_frames"] == 32
    assert saved["metrics"]["val"]["pixel_lr"]["f1"] == pytest.approx(res["pixel_lr"]["f1"])
    assert "fold 3 not read" in saved["notes"][0]
    assert "sha256" in saved["data_version"]

    out = capsys.readouterr().out
    assert "always_open" in out and "pixel_lr" in out
    assert "| test-001 |" in out                              # the PROJECT.md row is printed


def test_main_refuses_an_existing_run_id_before_loading_data(fake_rt_bene, tmp_path, monkeypatch):
    data, _ = fake_rt_bene
    runs = tmp_path / "runs"
    runs.mkdir()
    (runs / "blink-001.json").write_text("{}")

    def boom(*a, **k):
        raise AssertionError("data must not be loaded when the run id is already taken")

    monkeypatch.setattr(bp.rt_bene, "load_patches", boom)
    with pytest.raises(FileExistsError, match="--run-id"):
        bp.main(["--data", str(data), "--runs-dir", str(runs)])


def test_smoke_run_is_marked_in_the_notes(fake_rt_bene, tmp_path):
    data, _ = fake_rt_bene
    bp.main(["--data", str(data), "--runs-dir", str(tmp_path / "r"), "--run-id", "smoke-001",
             "--max-subjects-per-fold", "1", "--l2", "0.001", "--max-iter", "50"])
    saved = json.loads((tmp_path / "r" / "smoke-001.json").read_text())
    assert saved["notes"][0].startswith("SMOKE RUN")
    assert saved["config"]["train_frames"] == 64             # s001 + s003 only
