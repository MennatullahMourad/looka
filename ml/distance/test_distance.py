"""Tests for ml/distance. Run from the repo root:  python -m pytest ml/distance/test_distance.py -v

The real sizes below are arbitrary test numbers, not a recommended iris/eye size.
"""
import math

import pytest

from ml.distance import distance as dist
from ml.distance import ruler_test as rt

SIZE_CM = 1.0  # arbitrary test value


def test_round_trip_calibrate_then_estimate():
    focal = dist.calibrate_focal_px(known_distance_cm=40, real_size_cm=SIZE_CM, measured_px=25)
    assert dist.estimate_distance_cm(focal, SIZE_CM, 25) == pytest.approx(40)


@pytest.mark.parametrize("d", [20, 30, 45.5, 80])
def test_round_trip_any_distance(d):
    focal = 1000.0
    px = focal * SIZE_CM / d  # what the camera would measure at distance d
    f = dist.calibrate_focal_px(d, SIZE_CM, px)
    assert f == pytest.approx(focal)
    assert dist.estimate_distance_cm(f, SIZE_CM, px) == pytest.approx(d)


def test_farther_object_gives_smaller_measured_px():
    focal = dist.calibrate_focal_px(40, SIZE_CM, 25)
    near = dist.estimate_distance_cm(focal, SIZE_CM, 50)
    far = dist.estimate_distance_cm(focal, SIZE_CM, 10)
    assert far > near  # fewer pixels -> farther


@pytest.mark.parametrize("bad", [0, -1, -0.5, math.nan, math.inf, None, "30", True])
def test_bad_inputs_raise(bad):
    with pytest.raises(ValueError):
        dist.estimate_distance_cm(bad, SIZE_CM, 10)
    with pytest.raises(ValueError):
        dist.estimate_distance_cm(1000, bad, 10)
    with pytest.raises(ValueError):
        dist.estimate_distance_cm(1000, SIZE_CM, bad)
    with pytest.raises(ValueError):
        dist.calibrate_focal_px(bad, SIZE_CM, 10)
    with pytest.raises(ValueError):
        dist.calibrate_focal_px(40, bad, 10)
    with pytest.raises(ValueError):
        dist.calibrate_focal_px(40, SIZE_CM, bad)
    with pytest.raises(ValueError):
        dist.classify_too_close(bad)


def test_real_size_has_no_default():
    with pytest.raises(TypeError):
        dist.estimate_distance_cm(1000, measured_px=10)  # real_size_cm missing


def test_too_close_threshold_30():
    assert dist.classify_too_close(29.9) is True
    assert dist.classify_too_close(30) is False  # CONTRACT: distance < 30 cm
    assert dist.classify_too_close(45) is False
    assert dist.classify_too_close(35, threshold_cm=40) is True


def test_ruler_metrics_hand_computed():
    # errors: +2, -4, 0, +6
    pairs = [(25, 27), (32, 28), (40, 40), (28, 34)]
    m = rt.analyse(pairs)
    assert m["n"] == 4
    assert m["mae_cm"] == pytest.approx(3.0)        # (2+4+0+6)/4
    assert m["bias_cm"] == pytest.approx(1.0)       # (2-4+0+6)/4
    assert m["within_3cm_pct"] == pytest.approx(50)  # +2 and 0
    assert m["false_ok"] == 1          # true 28 (too close) -> est 34 (ok)
    assert m["false_too_close"] == 1   # true 32 (ok) -> est 28 (too close)
    assert m["n_truly_too_close"] == 2


def test_ruler_perfect_and_bad_input():
    m = rt.analyse([(20, 20), (50, 50)])
    assert m["mae_cm"] == 0 and m["bias_cm"] == 0 and m["within_3cm_pct"] == 100
    assert m["false_ok"] == 0 and m["false_too_close"] == 0
    with pytest.raises(ValueError):
        rt.analyse([])
    with pytest.raises(ValueError):
        rt.analyse([(0, 30)])


# --- child-iris calibration (synthetic numbers only, not phone measurements) ---

def test_iris_scale_round_trip():
    scale = dist.calibrate_iris_scale(40, [25, 25, 25])
    assert scale == pytest.approx(1000)  # 25 px * 40 cm
    assert dist.estimate_distance_from_scale(scale, 25) == pytest.approx(40)
    assert dist.estimate_distance_from_scale(scale, 40) == pytest.approx(25)
    assert dist.classify_too_close(dist.estimate_distance_from_scale(scale, 40)) is True


def test_iris_scale_matches_existing_formula():
    scale = dist.calibrate_iris_scale(35, [20])
    assert scale == pytest.approx(dist.calibrate_focal_px(35, 1.0, 20))
    assert dist.estimate_distance_from_scale(scale, 14) == pytest.approx(
        dist.estimate_distance_cm(scale, 1.0, 14))


def test_iris_scale_median_ignores_outlier():
    assert dist.calibrate_iris_scale(40, [25, 24, 26, 90, 25]) == pytest.approx(25 * 40)
    assert dist.calibrate_iris_scale(40, [24, 26]) == pytest.approx(25 * 40)  # even count


@pytest.mark.parametrize("bad", [[], [25, 0], [25, -3], [math.nan], [25, None], "25", None, 25])
def test_iris_scale_bad_samples_raise(bad):
    with pytest.raises(ValueError):
        dist.calibrate_iris_scale(40, bad)


@pytest.mark.parametrize("bad", [0, -1, math.nan, None])
def test_iris_scale_bad_numbers_raise(bad):
    with pytest.raises(ValueError):
        dist.calibrate_iris_scale(bad, [25])
    with pytest.raises(ValueError):
        dist.estimate_distance_from_scale(bad, 25)
    with pytest.raises(ValueError):
        dist.estimate_distance_from_scale(1000, bad)
