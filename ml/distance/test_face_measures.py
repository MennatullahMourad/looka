"""Tests for dist-003 helpers on NUMBERS only (no photos, no mediapipe, no ultralytics).
Run from the repo root:  python -m pytest ml/distance -q
"""
import copy
import json
import math
import os

import pytest

from ml.distance import dist003_compare as dc
from ml.distance import face_measures as fm
from ml.distance import yolo_face_widths as yf

CONFIG_PATH = os.path.join(os.path.dirname(__file__), "dist003_config.json")


@pytest.fixture
def cfg():
    with open(CONFIG_PATH, encoding="utf-8") as f:
        return json.load(f)


# ---------- names ----------
@pytest.mark.parametrize("person, name, pid", [
    ("child", "d30_01.jpg", "child_d30_1"),
    ("adult", "some/dir/d40_03.jpg.jpeg", "adult_d40_3"),
    ("child", "D20_02.JPG", "child_d20_2"),
])
def test_photo_id(person, name, pid):
    assert fm.photo_id(person, name) == pid
    assert yf.photo_id(person, name) == pid  # the standalone YOLO script gives the same ids


def test_photo_id_rejects_other_names():
    with pytest.raises(ValueError):
        fm.photo_id("child", "IMG_0001.jpg")
    assert yf.photo_id("child", "IMG_0001.jpg") is None


# ---------- measurements ----------
def face_landmarks(points: dict) -> list:
    lm = [(0.5, 0.5)] * 478
    lm = list(lm)
    for i, xy in points.items():
        lm[i] = xy
    return lm


def test_landmark_dist_px():
    lm = face_landmarks({468: (0.4, 0.5), 473: (0.6, 0.5), 234: (0.2, 0.5), 454: (0.8, 0.5)})
    assert fm.landmark_dist_px(lm, fm.IRIS_CENTRES, 1000, 2000) == pytest.approx(200.0)
    assert fm.landmark_dist_px(lm, fm.FACE_WIDTH, 1000, 2000) == pytest.approx(600.0)
    assert fm.landmark_dist_px(None, fm.FACE_WIDTH, 1000, 2000) is None
    assert fm.landmark_dist_px([(0, 0)] * 10, fm.FACE_WIDTH, 1000, 2000) is None


def test_normalise_px_plain_resize():
    assert fm.normalise_px(50.0, 1194, 2388) == pytest.approx(100.0)
    assert fm.normalise_px(None, 1194, 2388) is None
    with pytest.raises(ValueError):
        fm.normalise_px(1.0, 0, 2388)


def test_focal_from_exif_diagonal():
    # 31 mm, 2388 x 3184 -> 31 / 43.267 * 3980
    f = fm.focal_px_from_exif(31, 2388, 3184, 2388)
    assert f == pytest.approx(31 / math.hypot(36, 24) * 3980.0)
    assert f == pytest.approx(2851.6, abs=0.1)
    # a half-size copy of the same frame gives the same normalised focal
    assert fm.focal_px_from_exif(31, 1194, 1592, 2388) == pytest.approx(f)
    with pytest.raises(ValueError):
        fm.focal_px_from_exif(None, 2388, 3184, 2388)


# ---------- EXIF checks ----------
def ex(pid, f35=31.0, orientation=1, w=2388, h=3184):
    return {"id": pid, "width": w, "height": h, "f35": f35, "orientation": orientation}


def test_exif_ok():
    assert fm.exif_problems([ex("child_d20_1"), ex("child_d30_1", orientation=None)]) == []


def test_exif_orientation_1_none_6_8_allowed():
    for o in (1, None, 6, 8):
        assert fm.exif_problems([ex("child_d20_1", orientation=o)]) == []


def test_exif_missing_f35_stops():
    p = fm.exif_problems([ex("adult_d20_1", f35=None)])
    assert any("FocalLengthIn35mmFilm missing" in x for x in p)


def test_exif_orientation_and_mixed_sets_stop():
    assert fm.exif_problems([ex("child_d20_1", orientation=3)])
    assert fm.exif_problems([ex("child_d20_1", orientation=5)])
    assert fm.exif_problems([ex("child_d20_1"), ex("child_d30_1", orientation=8)])  # mixed
    assert fm.exif_problems([ex("child_d20_1"), ex("child_d30_1", w=1194, h=1592)])
    assert fm.exif_problems([ex("child_d20_1"), ex("child_d30_1", f35=26.0)])
    # different people may differ
    assert fm.exif_problems([ex("child_d20_1"), ex("adult_d20_1", f35=26.0)]) == []


# ---------- estimation on an ideal pinhole world ----------
F = 2851.6           # normalised focal px
IRIS_A, IRIS_C = 1.17, 1.10        # real iris cm: adult, child
IPD_A, IPD_C = 6.228, 5.547        # real IPD cm (= config values -> Family A exact)
H_RATIO = 1.05                     # horizontal iris px / mean iris px (eyelid shortens the vertical)
FACE_A, FACE_C = 14.0, 12.0
BOX_A, BOX_C = 16.0, 13.5


def rec(pid, person, d, reason=None, box=True, focal=F):
    iris, ipd, face, bx = (IRIS_A, IPD_A, FACE_A, BOX_A) if person == "adult" else (IRIS_C, IPD_C, FACE_C, BOX_C)
    ok = reason is None
    return {"id": pid, "person": person, "true_cm": float(d), "img_w": 2388, "reason": reason, "focal": focal,
            "iris": F * iris / d if ok else None, "iris_h": F * iris * H_RATIO / d if ok else None,
            "ipd": F * ipd / d if ok else None,
            "face": F * face / d if ok else None, "box": F * bx / d if box else None}


def world():
    rs = [rec(f"adult_d{d}_1", "adult", d) for d in (20, 25, 30, 50)]
    rs += [rec(f"adult_d40_{k}", "adult", 40) for k in (1, 2, 3)]
    rs += [rec(f"child_d{d}_{k}", "child", d) for d in (20, 25, 30, 50) for k in (1, 2)]
    rs += [rec(f"child_d40_{k}", "child", 40) for k in (1, 2, 3)]
    return rs


def by_id(rows):
    return {r["id"]: r for r in rows}


def test_reference_and_family_b_exact_for_adult(cfg):
    rows = by_id(fm.estimate_all(world(), cfg))
    r = rows["adult_d25_1"]
    for m in ("R", "M1B", "M2B", "M3B", "M4B", "M5B"):
        assert r["est"][m] == pytest.approx(25.0), m
    assert rows["adult_d40_1"]["role"] == "calib+fit"
    assert rows["child_d40_1"]["role"] == "calib"
    assert rows["adult_d40_1"]["fail"]["R"] == "calib"


def test_family_b_transfers_adult_size_ratio_to_child(cfg):
    rows = by_id(fm.estimate_all(world(), cfg))
    r = rows["child_d30_1"]
    assert r["est"]["R"] == pytest.approx(30.0)            # own calibration: exact
    assert r["est"]["M1B"] == pytest.approx(30 * IRIS_A / IRIS_C)   # adult iris assumed
    assert r["est"]["M3B"] == pytest.approx(30 * FACE_A / FACE_C)
    assert r["est"]["M5B"] == pytest.approx(sorted([30 * IRIS_A / IRIS_C, 30 * IPD_A / IPD_C,
                                                    30 * FACE_A / FACE_C])[1])


def test_family_a_uses_config_constants(cfg):
    rows = by_id(fm.estimate_all(world(), cfg))
    a, c = rows["adult_d50_1"], rows["child_d20_1"]
    assert a["est"]["M1A"] == pytest.approx(50.0)                     # 11.7 mm = adult truth here
    assert a["est"]["M2A"] == pytest.approx(50.0)                     # 62.28 mm = adult truth here
    assert a["est"]["M1Ah"] == pytest.approx(50.0 / H_RATIO)
    assert c["est"]["M1A"] == pytest.approx(20 * 1.17 / IRIS_C)
    assert c["est"]["M2A"] == pytest.approx(20 * 5.547 / IPD_C)      # age-10 IPD from config


def test_child_photos_never_change_family_b_constants(cfg):
    w1 = world()
    w2 = copy.deepcopy(w1)
    for r in w2:
        if r["person"] == "child":
            for k in ("iris", "ipd", "face", "box"):
                r[k] *= 1.37
    assert fm.fit_family_b(w1, "adult", 40.0) == fm.fit_family_b(w2, "adult", 40.0)


def test_failures_are_kept_and_counted(cfg):
    w = world()
    w[0] = rec("adult_d20_1", "adult", 20, reason="no_face", box=True)
    w[1] = rec("adult_d25_1", "adult", 25, box=False)
    rows = by_id(fm.estimate_all(w, cfg))
    r0 = rows["adult_d20_1"]
    assert r0["fail"]["M1Ah"] == "no_face"
    assert r0["fail"]["M1A"] == "no_face" and r0["fail"]["R"] == "no_face" and r0["fail"]["M5B"] == "part_failed"
    assert r0["est"]["M4B"] == pytest.approx(20.0)        # YOLO still works
    assert rows["adult_d25_1"]["fail"]["M4B"] == "no_box"
    allrows = list(rows.values())
    assert fm.mp_failed_yolo_found(allrows) == 1
    main = fm.main_set(allrows, 40.0)
    assert len(main) == 12
    s = fm.metrics([r for r in main if r["person"] == "adult"], "M1A", 30.0, 3.0)
    assert s["n"] == 4 and s["failures"] == 1
    common = fm.common_set(main)
    assert {r["id"] for r in common}.isdisjoint({"adult_d20_1", "adult_d25_1"})
    assert len(common) == 10


def test_missing_exif_is_a_failure_not_a_drop(cfg):
    w = world()
    w[2] = rec("adult_d30_1", "adult", 30, focal=None)
    r = by_id(fm.estimate_all(w, cfg))["adult_d30_1"]
    assert r["fail"]["M1A"] == r["fail"]["M1Ah"] == r["fail"]["M2A"] == "no_exif"
    assert r["est"]["M1B"] == pytest.approx(30.0)


def test_no_fit_photo_means_method_fails(cfg):
    w = [r for r in world() if not (r["person"] == "adult" and r["true_cm"] == 40)]
    rows = fm.estimate_all(w, cfg)
    assert all(r["fail"]["M1B"] == "no_fit" for r in rows if r["reason"] is None)
    assert all(r["fail"]["R"] in ("no_calib", "calib") for r in rows if r["person"] == "adult")


def test_metrics_values():
    rows = [{"true_cm": t, "est": {"X": e}} for t, e in [(20, 23), (30, 28), (50, 50), (25, None)]]
    s = fm.metrics(rows, "X", 30.0, 3.0)
    assert s["n"] == 4 and s["failures"] == 1
    assert s["mae_cm"] == pytest.approx(5 / 3)
    assert s["bias_cm"] == pytest.approx(1 / 3)
    assert s["max_abs_cm"] == pytest.approx(3.0)
    assert s["within_pct"] == pytest.approx(100.0)
    assert s["false_too_close"] == 1 and s["false_ok"] == 0
    empty = fm.metrics([{"true_cm": 20, "est": {"X": None}}], "X", 30.0, 3.0)
    assert empty["failures"] == 1 and empty["mae_cm"] is None


# ---------- build_record (MediaPipe gate reused unchanged) ----------
def iris_landmarks(cx, cy, r, base):
    return {base: (cx, cy), base + 1: (cx + r, cy), base + 2: (cx, cy - r),
            base + 3: (cx - r, cy), base + 4: (cx, cy + r)}


def test_build_record_normalises_and_gates(cfg):
    pts = {**iris_landmarks(0.4, 0.5, 0.02, 468), **iris_landmarks(0.6, 0.5, 0.02, 473),
           234: (0.2, 0.5), 454: (0.8, 0.5)}
    lm = face_landmarks(pts)
    exif = {"f35": 31.0, "width": 1194, "height": 1592}
    yolo = {"n_boxes": "1", "box_w_px": "800.0", "img_w": "1194"}
    r = dc.build_record("adult_d40_1", "adult", 40.0, lm, 1194, 1592, exif, yolo, cfg)
    assert r["reason"] is None
    # mean of horizontal (0.04 * 1194 px) and vertical (0.04 * 1592 px) diameters, x2 to width 2388
    assert r["iris"] == pytest.approx((0.04 * 1194 + 0.04 * 1592) / 2 * 2)
    assert r["ipd"] == pytest.approx(0.2 * 1194 * 2)
    assert r["face"] == pytest.approx(0.6 * 1194 * 2)
    assert r["iris_h"] == pytest.approx(0.04 * 1194 * 2)          # horizontal only
    assert r["box"] == pytest.approx(1600.0)
    assert r["focal"] == pytest.approx(fm.focal_px_from_exif(31, 2388, 3184, 2388))

    nf = dc.build_record("adult_d40_2", "adult", 40.0, None, 1194, 1592, exif,
                         {"n_boxes": "0", "box_w_px": "", "img_w": "1194"}, cfg)
    assert nf["reason"] == "no_face" and nf["iris"] is None and nf["box"] is None


def test_build_record_head_angle_blocks_all_mediapipe_methods(cfg):
    pts = {**iris_landmarks(0.4, 0.5, 0.02, 468), **iris_landmarks(0.6, 0.5, 0.01, 473),
           234: (0.2, 0.5), 454: (0.8, 0.5)}
    r = dc.build_record("child_d30_1", "child", 30.0, face_landmarks(pts), 2388, 3184,
                        {"f35": 31.0, "width": 2388, "height": 3184}, None, cfg)
    assert r["reason"] == "head_angle"
    assert r["iris"] is None and r["iris_h"] is None and r["ipd"] is None and r["face"] is None


# ---------- YOLO helpers ----------
def test_pick_box():
    assert yf.pick_box([], 0.25) == (0, None, None)
    assert yf.pick_box([(100.0, 0.2)], 0.25) == (0, None, None)
    assert yf.pick_box([(100.0, 0.5), (300.0, 0.9), (50.0, 0.3)], 0.25) == (3, 300.0, 0.9)


def test_under_ml_data():
    assert yf.under_ml_data("ml/data/dist003/yolo_boxes.csv")
    assert not yf.under_ml_data("ml/distance/yolo_boxes.csv")


# ---------- config ----------
def test_config_constants_match_the_plan(cfg):
    assert cfg["run_id"] == "dist-003"
    assert cfg["iris_mm"]["value"] == 11.7
    assert cfg["gate"]["max_eye_mismatch"] == 0.15 and cfg["gate"]["min_iris_px"] == 8.0
    assert cfg["landmarks"]["iris_centres"] == [468, 473] and cfg["landmarks"]["face_width"] == [234, 454]
    assert cfg["family_b"]["fit_person"] == "adult" and cfg["family_b"]["fit_distance_cm"] == 40
    assert cfg["ref_width_px"]["value"] == 2388
    assert cfg["focal"]["film_diagonal_mm"] == pytest.approx(fm.FILM_DIAG_MM, abs=1e-3)
    assert "brother" not in cfg["persons"]["adult"]["dir"]   # old WhatsApp set is not used


def test_config_gate_matches_iris_px():
    from ml.distance import iris_px as ip
    with open(CONFIG_PATH, encoding="utf-8") as f:
        c = json.load(f)
    assert c["gate"]["max_eye_mismatch"] == ip.MAX_EYE_MISMATCH
    assert c["gate"]["min_iris_px"] == ip.MIN_IRIS_PX


def test_ipd_follows_the_cited_regressions(cfg):
    age = cfg["persons"]["child"]["age_years"]
    assert cfg["persons"]["child"]["ipd_key"] == "child_age_10_female"
    assert cfg["ipd_mm"]["child_age_10_female"]["value"] == pytest.approx(
        41.76 + 1.891 * age - 0.052 * age ** 2, abs=0.005)
    age = cfg["persons"]["adult"]["age_years"]
    assert age == 18.0 and cfg["persons"]["adult"]["ipd_key"] == "adult_age_18_male"
    male = 43.36 + 1.663 * age - 0.034 * age ** 2
    print(f"adult IPD at 18.0 = {male:.3f} mm")
    assert cfg["ipd_mm"]["adult_age_18_male"]["value"] == pytest.approx(male, abs=0.005)


def test_iris_horizontal_px():
    lm = face_landmarks({469: (0.42, 0.5), 471: (0.38, 0.5), 474: (0.63, 0.5), 476: (0.57, 0.5)})
    assert fm.iris_horizontal_px(lm, 1000, 2000) == pytest.approx((40 + 60) / 2)
    assert fm.iris_horizontal_px(None, 1000, 2000) is None


def test_config_with_null_yolo_fields_is_refused(cfg):
    assert fm.config_problems(cfg) == []                     # all fields filled (2026-12-01)
    assert yf.yolo_config_problems(cfg["yolo"]) == []
    empty = copy.deepcopy(cfg)
    empty["yolo"]["weights_sha256"] = None
    assert fm.config_problems(empty) == ["yolo.weights_sha256 is null"]
    assert yf.yolo_config_problems(empty["yolo"]) == ["yolo.weights_sha256 is null"]
    full = copy.deepcopy(cfg)
    full["ipd_mm"]["adult_age_18_male"]["value"] = None
    assert fm.config_problems(full) == ["ipd_mm.adult_age_18_male.value is null"]


def test_pairs_horizontal():
    pts = {**iris_landmarks(0.4, 0.5, 0.02, 468), **iris_landmarks(0.6, 0.5, 0.02, 473)}
    ok, d = fm.pairs_horizontal(face_landmarks(pts), 1000, 1000)
    assert ok and len(d) == 2 and abs(d[0][0]) > abs(d[0][1])
    # one eye's "horizontal" pair actually vertical (wrong landmark order) -> False
    pts[474], pts[476] = (0.6, 0.47), (0.6, 0.53)
    assert fm.pairs_horizontal(face_landmarks(pts), 1000, 1000)[0] is False
    assert fm.pairs_horizontal(None, 1000, 1000) == (False, [])
