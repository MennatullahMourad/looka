"""Tests for ml/distance/iris_px.py on MADE-UP landmark values only (no images, no model,
no mediapipe needed). Run from the repo root:  python -m pytest ml/distance -q
"""
import pytest

from ml.distance import distance as dist
from ml.distance import iris_px as ip

W, H = 1000, 1000  # square image so normalised units map 1:1 to px * 1000


def make_face(diam_a_px, diam_b_px, width=W, height=H):
    """478 dummy landmarks with two circular irises of the given diameters (px)."""
    lms = [(0.5, 0.5)] * 478
    for idx, cx, d in ((ip.IRIS_A, 0.40, diam_a_px), (ip.IRIS_B, 0.60, diam_b_px)):
        rx, ry = d / 2 / width, d / 2 / height
        c, a, b, cc, dd = idx
        lms[c] = (cx, 0.5)
        lms[a] = (cx + rx, 0.5)
        lms[b] = (cx, 0.5 - ry)
        lms[cc] = (cx - rx, 0.5)
        lms[dd] = (cx, 0.5 + ry)
    return lms


def test_equal_eyes_reliable():
    r = ip.iris_px_from_landmarks(make_face(20, 20), W, H)
    assert r["reliable"] is True and r["reason"] is None
    assert r["iris_px"] == pytest.approx(20)


def test_non_square_image_uses_width_and_height():
    r = ip.iris_px_from_landmarks(make_face(24, 24, width=640, height=480), 640, 480)
    assert r["iris_px"] == pytest.approx(24)


def test_eye_diameter_averages_horizontal_and_vertical():
    lms = make_face(20, 20)
    c, a, b, cc, dd = ip.IRIS_A
    lms[b] = (0.40, 0.5 - 0.015)  # vertical half-diameter 15 px instead of 10
    lms[dd] = (0.40, 0.5 + 0.015)
    assert ip.eye_diameter_px(lms, ip.IRIS_A, W, H) == pytest.approx((20 + 30) / 2)


def test_no_face():
    for lms in (None, [], [(0.5, 0.5)] * 468):
        r = ip.iris_px_from_landmarks(lms, W, H)
        assert r == {"iris_px": None, "reliable": False, "reason": "no_face"}


def test_head_angle_when_eyes_differ_over_15pct():
    r = ip.iris_px_from_landmarks(make_face(20, 16), W, H)  # 20 % mismatch
    assert r["reliable"] is False and r["reason"] == "head_angle"
    ok = ip.iris_px_from_landmarks(make_face(20, 18), W, H)  # 10 % mismatch
    assert ok["reliable"] is True


def test_too_small_below_8px():
    r = ip.iris_px_from_landmarks(make_face(6, 6), W, H)
    assert r["reliable"] is False and r["reason"] == "too_small"
    assert r["iris_px"] == pytest.approx(6)
    assert ip.iris_px_from_landmarks(make_face(8, 8), W, H)["reliable"] is True


def test_bad_image_size_raises():
    with pytest.raises(ValueError):
        ip.iris_px_from_landmarks(make_face(20, 20), 0, H)


def test_pipeline_with_calibration_functions():
    # calibrate at 40 cm with 20 px irises, then a 32 px iris -> 25 cm -> too close
    samples = [ip.iris_px_from_landmarks(make_face(d, d), W, H)["iris_px"] for d in (19.5, 20, 20.5)]
    scale = dist.calibrate_iris_scale(40, samples)
    now = ip.iris_px_from_landmarks(make_face(32, 32), W, H)["iris_px"]
    d = dist.estimate_distance_from_scale(scale, now)
    assert d == pytest.approx(25)
    assert dist.classify_too_close(d) is True
