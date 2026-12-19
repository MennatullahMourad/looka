"""Tests for the --person generalisation of sim_grey_zone.py and focal_by_person.py.

Two kinds:
  - numbers only (no photos, no mediapipe): argument parsing, set building on an ideal pinhole;
  - regression on the real dist-001 / dist-002 photos: the grey-001 / focal-001 numbers
    (2.53, 3.52, 27.66, 27.58, 28.32) must come out again. Skipped when the photos, the model or
    mediapipe are not on this laptop (photos are local only, never in git).
Run from the repo root:  python -m pytest ml/distance -q
"""
import argparse
import os
import sys

import pytest

from ml.distance import focal_by_person as fbp
from ml.distance import sim_grey_zone as sgz
from ml.distance.iris_stats import add_people_args, people_from_args


def parse(argv):
    ap = argparse.ArgumentParser()
    add_people_args(ap)
    return people_from_args(ap.parse_args(argv))


# ---------- argument parsing ----------

def test_old_form_and_person_form_give_the_same_people():
    old = parse(["--brother", "B", "--sister", "S"])
    new = parse(["--person", "brother=B", "--person", "sister=S"])
    assert old == new == [("brother", "B"), ("sister", "S")]


def test_old_form_order_is_brother_then_sister_whatever_the_command_order():
    assert parse(["--sister", "S", "--brother", "B"]) == [("brother", "B"), ("sister", "S")]


def test_more_people_and_mixed_forms():
    assert parse(["--brother", "B", "--person", "kid2=K"]) == [("brother", "B"), ("kid2", "K")]


@pytest.mark.parametrize("argv", [
    ["--person", "a=A"],                                   # only one person
    ["--person", "a=A", "--person", "a=B"],                # repeated name
    ["--brother", "B", "--person", "brother=C"],           # repeated through both forms
    ["--person", "noequals", "--person", "b=B"],           # bad format
])
def test_bad_people_arguments_stop(argv):
    with pytest.raises(SystemExit):
        parse(argv)


# ---------- set building on an ideal pinhole (no photos) ----------

def rec(file, true_cm, iris_px, width=1000, height=1000):
    return dict(file=file, true_cm=true_cm, iris_px=iris_px, reliable=True, reason=None,
                width=width, height=height, exif={"f35": None, "f_mm": None})


def person(scale, width=1000):
    """Photos of someone whose iris px = scale / distance (scale = focal * real iris size)."""
    k = width / 1000
    return [rec(f"d{d}_01.jpg", float(d), scale * k / d, width, width) for d in (20, 30, 40, 50)]


def test_build_sets_labels_and_order():
    _, sets = sgz.build_sets({"a": person(3000), "b": person(3300)}, 40.0)
    assert list(sets) == ["a own-iris", "b own-iris",
                          "a 1.17 fallback, b's focal", "b 1.17 fallback, a's focal"]


def test_build_sets_own_iris_exact_and_fallback_scaled_by_iris_ratio():
    # b's iris is 10 % bigger than a's -> a's focal (assuming 1.17) used on b reads b 10 % closer
    _, sets = sgz.build_sets({"a": person(3000), "b": person(3300)}, 40.0)
    for t, e in sets["a own-iris"] + sets["b own-iris"]:
        assert e == pytest.approx(t)
    for t, e in sets["b 1.17 fallback, a's focal"]:
        assert e == pytest.approx(t * 3000 / 3300)
    for t, e in sets["a 1.17 fallback, b's focal"]:
        assert e == pytest.approx(t * 3300 / 3000)
    assert [t for t, _ in sets["a own-iris"]] == [20.0, 30.0, 50.0]   # 40 cm = calibration


def test_build_sets_three_people_gives_all_ordered_pairs():
    _, sets = sgz.build_sets({"a": person(3000), "b": person(3000), "c": person(3000)}, 40.0)
    assert len(sets) == 3 + 6


def test_median_sets_keeps_only_distances_with_several_photos():
    sets = {"x": [(20.0, 21.0), (20.0, 23.0), (30.0, 31.0)], "y": [(20.0, 20.0)]}
    assert sgz.median_sets(sets) == {"x": [(20.0, 22.0)]}


def test_analyse_focal_swap_and_exif_on_ideal_pinhole():
    a, b = person(3000), person(3300, width=2000)    # b: other resolution, iris 10 % bigger
    for r in b:
        r["exif"] = {"f35": 31, "f_mm": 3.3}
    res = fbp.analyse_focal({"a": a, "b": b}, 40.0)
    assert res["norm"]["b"] / res["norm"]["a"] == pytest.approx(1.1)
    swap = {(s["photos"], s["focal"]): s for s in res["swap"]}
    assert swap[("a", "a's (1.17 assumed)")]["mae_cm"] == pytest.approx(0, abs=1e-9)
    assert swap[("b", "a's (1.17 assumed)")]["bias_cm"] < 0      # bigger iris -> read closer
    assert res["exif"]["person"] == "b"                         # first person with EXIF
    assert res["exif"]["conv"]["long"] == pytest.approx(31 / 36)


def test_analyse_focal_without_exif_skips_part_3():
    assert fbp.analyse_focal({"a": person(3000), "b": person(3300)}, 40.0)["exif"] is None


# ---------- regression on the real photos (grey-001 / focal-001) ----------

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.path.join(REPO, "ml", "data")
BROTHER = os.path.join(DATA, "iris_photos", "brother")
SISTER = os.path.join(DATA, "iris_photos", "sister")
MODEL = os.path.join(DATA, "models", "face_landmarker.task")


def short_path(p: str) -> str:
    """MediaPipe cannot open non-ASCII Windows paths (Shaimaa's laptop) -> 8.3 short path."""
    if sys.platform != "win32":
        return p
    import ctypes
    buf = ctypes.create_unicode_buffer(1024)
    n = ctypes.windll.kernel32.GetShortPathNameW(p, buf, 1024)
    return buf.value if 0 < n < 1024 else p


@pytest.fixture(scope="module")
def real():
    pytest.importorskip("mediapipe")
    pytest.importorskip("PIL")
    if not all(os.path.exists(p) for p in (BROTHER, SISTER, MODEL)):
        pytest.skip("dist-001/002 photos or model not on this laptop (ml/data is local only)")
    from ml.distance.photo_ruler_check import list_photos
    model = short_path(MODEL)
    return {p: [fbp.measure_with_exif(f, model) for f in list_photos(short_path(d))]
            for p, d in (("brother", BROTHER), ("sister", SISTER))}


def test_real_grey_001_numbers(real):
    _, sets = sgz.build_sets(real, 40.0)
    own_b = dict(sets["brother own-iris"])
    assert round(own_b[30.0], 2) == 28.32                              # dist-001 false too close
    fb = [round(e, 2) for t, e in sets["sister 1.17 fallback, brother's focal"] if t == 30.0]
    assert fb == [27.66, 27.58]                                       # dist-002 fallback at 30 cm
    tot = {"fixed": [0, 0, 0], "grey": [0, 0, 0]}
    for pairs in sets.values():
        for rn, rule in (("fixed", sgz.fixed_rule), ("grey", sgz.grey_rule)):
            s = sgz.score(pairs, rule)
            tot[rn] = [a + b for a, b in zip(tot[rn], (s["false_too_close"], s["false_ok"], s["not_sure"]))]
    assert tot == {"fixed": [3, 0, 0], "grey": [0, 0, 8]}


def test_real_focal_001_numbers(real):
    res = fbp.analyse_focal(real, 40.0)
    swap = {(s["photos"], s["focal"]): s for s in res["swap"]}
    assert round(swap[("sister", "sister's (1.17 assumed)")]["mae_cm"], 2) == 2.53
    assert round(swap[("sister", "brother's (1.17 assumed)")]["mae_cm"], 2) == 3.52
    assert round(swap[("brother", "brother's (1.17 assumed)")]["mae_cm"], 2) == 2.44
    exif = {(s["photos"], s["focal"]): s for s in res["exif"]["test"]}
    assert round(exif[("sister", "EXIF diag")]["mae_cm"], 2) == 2.52
    assert round(exif[("sister", "EXIF long")]["mae_cm"], 2) == 2.90
