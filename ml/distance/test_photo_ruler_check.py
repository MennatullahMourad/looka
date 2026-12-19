"""Tests for ml/distance/photo_ruler_check.py on NUMBERS only (no photos, no model, no mediapipe).
Run from the repo root:  python -m pytest ml/distance -q
"""
import pytest

from ml.distance import photo_ruler_check as prc
from ml.distance.distance import calibrate_iris_scale, estimate_distance_from_scale


@pytest.mark.parametrize("name, cm", [
    ("d40_02.jpg", 40.0),
    ("d20_01.JPG", 20.0),
    ("d40_01.jpg.jpeg", 40.0),   # double extension, as in the brother folder
    ("some/dir/d50_02.png", 50.0),
])
def test_true_cm_from_name(name, cm):
    assert prc.true_cm_from_name(name) == cm


@pytest.mark.parametrize("name", ["photo.jpg", "d40.jpg", "x40_01.jpg", "dab_01.jpg"])
def test_true_cm_from_name_rejects_other_names(name):
    assert prc.true_cm_from_name(name) is None


def rec(file, true_cm, iris_px, reliable=True, reason=None, width=1000):
    return dict(file=file, true_cm=true_cm, iris_px=iris_px, reliable=reliable, reason=reason, width=width)


def test_ideal_pinhole_is_exact():
    # scale 3000 px*cm: 40 cm -> 75 px, 20 cm -> 150 px, 50 cm -> 60 px
    res = prc.evaluate([rec("d40_01.jpg", 40, 75), rec("d20_01.jpg", 20, 150), rec("d50_01.jpg", 50, 60)], 40)
    assert res["scale"] == pytest.approx(3000)
    assert res["calibrated"]["mae_cm"] == pytest.approx(0)
    assert res["calibrated"]["n"] == 2


def test_only_reliable_photos_at_the_calibration_distance_calibrate():
    records = [rec("d40_01.jpg", 40, 75), rec("d40_02.jpg", 40, 10, reliable=False, reason="head_angle"),
               rec("d30_01.jpg", 30, 100)]
    res = prc.evaluate(records, 40)
    assert res["calib_files"] == ["d40_01.jpg"]
    assert res["scale"] == pytest.approx(calibrate_iris_scale(40, [75]))
    unreliable = res["rows"][1]
    assert unreliable["estimated_cm"] is None and unreliable["calibration"] is False


def test_no_calibration_photo_raises():
    with pytest.raises(ValueError):
        prc.evaluate([rec("d30_01.jpg", 30, 100)], 40)


# iris_px values measured on 2026-11-21 (dist-002, numbers only; the photos stay in ml/data/)
DIST002 = [("d20_01.jpg", 20, 141.34), ("d20_02.jpg", 20, 136.95), ("d25_01.jpg", 25, 135.04),
           ("d25_02.jpg", 25, 122.59), ("d30_01.jpg", 30, 110.28), ("d30_02.jpg", 30, 110.61),
           ("d40_01.jpg", 40, 83.34), ("d40_02.jpg", 40, 83.73), ("d40_03.jpg", 40, 83.92),
           ("d50_01.jpg", 50, 73.68), ("d50_02.jpg", 50, 73.45)]


def test_one_distance_calibration_reproduces_dist002():
    records = [rec(f, cm, px, width=2388) for f, cm, px in DIST002]
    ref = [rec(f"d40_0{i}.jpg.jpeg", 40, px, width=1194) for i, px in enumerate((38.14, 38.11, 38.93), 1)]
    fallback = prc.fallback_focal_px(ref, 40, 1.17)
    res = prc.evaluate(records, 40, fallback)

    assert res["scale"] == pytest.approx(83.73 * 40)       # median of the three d40 photos
    assert fallback[0] == pytest.approx(38.14 * 40 / 1.17)  # median of the reference d40 photos
    d20 = res["rows"][0]
    assert d20["estimated_cm"] == pytest.approx(estimate_distance_from_scale(83.73 * 40, 141.34))
    assert d20["estimated_cm"] == pytest.approx(23.70, abs=0.01)

    c = res["calibrated"]
    assert (c["n"], c["false_ok"], c["false_too_close"]) == (8, 0, 0)
    assert c["mae_cm"] == pytest.approx(2.53, abs=0.01)
    assert c["bias_cm"] == pytest.approx(0.25, abs=0.01)
    assert c["within_3cm_pct"] == pytest.approx(50.0)

    f = res["fallback_test"]
    assert f["mae_cm"] == pytest.approx(3.52, abs=0.01)
    assert f["bias_cm"] == pytest.approx(-2.56, abs=0.01)
    assert f["false_too_close"] == 2
