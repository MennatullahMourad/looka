"""T3 calibration on synthetic, deliberately over-confident scores."""
import numpy as np

from ml.blink import calibrate as c


def _data(n=20000, seed=0, sharp=3.0):
    rng = np.random.default_rng(seed)
    true_z = rng.normal(-2.5, 2.0, n)  # mostly open eyes, like blink data
    y = (rng.random(n) < c.sigmoid(true_z)).astype(int)
    p_over = c.sigmoid(true_z * sharp)  # a model that is 3x too confident
    clip = np.repeat(np.arange(n // 100), 100).astype(str)
    return p_over, y, clip


def test_temperature_recovers_the_overconfidence():
    p, y, _ = _data()
    t = c.fit_temperature(c.logit(p), y)
    assert 2.5 < t < 3.5
    assert c.ece(c.sigmoid(c.logit(p) / t), y) < c.ece(p, y) / 2


def test_two_fold_reports_on_unseen_clips_and_band_keeps_error_low():
    p, y, clip = _data()
    res = c.two_fold(p, y, clip, max_error=0.05, threshold_raw=0.5)
    for r in res.values():
        assert r["calibrated"]["ece"] < r["raw"]["ece"]
        assert r["calibrated"]["error_decided"] <= 0.06  # fitted on the other half, so a little slack
        assert 0.5 < r["calibrated"]["coverage"] <= 1.0
        lo, hi = r["band"]
        assert lo <= r["threshold"] <= hi


def test_split_by_clip_never_cuts_a_clip():
    clip = np.repeat(np.array(["a", "b", "c", "d"]), 5)
    mask = c.split_by_clip(clip)
    for name in "abcd":
        assert len(set(mask[clip == name])) == 1
    assert 0 < mask.sum() < len(mask)
