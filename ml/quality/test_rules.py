"""Tests for ml/quality/rules.py on MADE-UP arrays and landmarks only (no images, no model).

Needs numpy + opencv (D:\\looka-venv). With a Python that lacks them, the module is skipped.
Plain asserts only, so the tests also run without pytest.
"""
try:
    import cv2
    import numpy as np
except ImportError:  # e.g. system Python without numpy/opencv
    import pytest
    pytest.skip("numpy/opencv not installed", allow_module_level=True)

from ml.distance import iris_px as ip
from ml.quality import rules as q

W, H = 400, 300


def checkerboard(w=W, h=H, cell=4, lo=60, hi=200):
    yy, xx = np.mgrid[0:h, 0:w]
    return np.where(((xx // cell) + (yy // cell)) % 2 == 0, lo, hi).astype(np.uint8)


def make_face(diam_a=20, diam_b=20, w=W, h=H):
    """478 made-up landmarks: two irises + eye corners around the image centre."""
    lms = [(0.5, 0.5)] * 478
    for idx, cx, d in ((ip.IRIS_A, 0.40, diam_a), (ip.IRIS_B, 0.60, diam_b)):
        rx, ry = d / 2 / w, d / 2 / h
        c, a, b, cc, dd = idx
        lms[c], lms[a], lms[b], lms[cc], lms[dd] = (cx, .5), (cx + rx, .5), (cx, .5 - ry), (cx - rx, .5), (cx, .5 + ry)
    for i, x in zip(q.EYE_CORNERS, (0.35, 0.45, 0.55, 0.65)):
        lms[i] = (x, 0.5)
    return lms


def raises_value_error(fn, *a):
    try:
        fn(*a)
    except ValueError:
        return True
    return False


def test_brightness_and_dark():
    assert q.mean_brightness(np.full((10, 10), 10, np.uint8)) == 10
    r = q.check_quality(np.full((H, W), 10, np.uint8), make_face())
    assert r["reliable"] is False and r["reason"] == "dark"


def test_dark_wins_over_no_face():
    r = q.check_quality(np.full((H, W), 10, np.uint8), None)
    assert r["reason"] == "dark"


def test_laplacian_sharp_vs_blurred():
    sharp = checkerboard()
    blurred = cv2.GaussianBlur(sharp, (15, 15), 0)
    assert q.laplacian_var(sharp) > q.laplacian_var(blurred)
    assert q.laplacian_var(np.full((20, 20), 128, np.uint8)) == 0


def test_sharp_bright_face_is_reliable():
    r = q.check_quality(checkerboard(), make_face())
    assert r["reliable"] is True and r["reason"] is None
    assert r["blur_var"] is not None and r["blur_var"] >= q.BLUR_VAR


def test_blurred_eye_region_gives_blur():
    img = checkerboard()
    img = cv2.GaussianBlur(img, (31, 31), 0)
    r = q.check_quality(img, make_face())
    assert r["reliable"] is False and r["reason"] == "blur"


def test_blur_only_looks_at_eye_region():
    img = cv2.GaussianBlur(checkerboard(), (31, 31), 0)  # whole frame blurry ...
    sharp = checkerboard()
    img[100:200, 60:340] = sharp[100:200, 60:340]       # ... except around the eyes
    assert q.check_quality(img, make_face())["reliable"] is True


def test_no_face_and_head_angle_reused_from_iris_px():
    assert q.check_quality(checkerboard(), None)["reason"] == "no_face"
    assert q.check_quality(checkerboard(), make_face(20, 14))["reason"] == "head_angle"


def test_too_small_is_not_a_quality_reason():
    r = q.check_quality(checkerboard(), make_face(5, 5))
    assert ip.iris_px_from_landmarks(make_face(5, 5), W, H)["reason"] == "too_small"
    assert r["reason"] != "too_small"
    assert r["reason"] in (None, "dark", "no_face", "head_angle", "blur")


def test_only_contract_reasons():
    cases = [(np.full((H, W), 10, np.uint8), make_face()), (checkerboard(), None),
             (checkerboard(), make_face(20, 14)), (cv2.GaussianBlur(checkerboard(), (31, 31), 0), make_face()),
             (checkerboard(), make_face())]
    for img, lms in cases:
        assert q.check_quality(img, lms)["reason"] in (None, "dark", "no_face", "head_angle", "blur")


def test_bad_input_raises():
    assert raises_value_error(q.mean_brightness, np.zeros((2, 2, 3), np.uint8))
    assert raises_value_error(q.check_quality, "not an image", None)
    assert raises_value_error(q.laplacian_var, np.zeros((0, 0), np.uint8))
