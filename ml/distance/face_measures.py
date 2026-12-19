"""dist-003: pure helpers for distance without per-child calibration (no mediapipe, no photos).

Measurements (MediaPipe Face Landmarker, 478 normalised (x, y) landmarks of one face):
  iris px          -> ml/distance/iris_px.py (unchanged, incl. the reliable gate)
  iris-centre dist -> landmarks 468 <-> 473 (M2)
  face width       -> landmarks 234 <-> 454 (face-oval cheek/tragion points, M3)
All px sizes are normalised to one image width (config ref_width_px) before use.

Focal length from EXIF, diagonal convention:
  f_px = FocalLengthIn35mmFilm / 43.267 mm * image diagonal px   (then normalised to ref width)

Family A: d = f_px * real_size_cm / px           (literature size, M1 iris, M2 IPD)
Family B: d = K / px, K = median(px at 40 cm) * 40 on the ADULT's d40 photos only
Constants and their sources: ml/distance/dist003_config.json.
"""
from __future__ import annotations

import math
import os
import re
import statistics

from ml.distance.distance import calibrate_iris_scale, estimate_distance_cm, estimate_distance_from_scale
from ml.distance.ruler_test import analyse

FILM_DIAG_MM = math.hypot(36.0, 24.0)  # 43.267 mm, 35 mm film frame
IRIS_CENTRES = (468, 473)
FACE_WIDTH = (234, 454)
IRIS_HORIZONTAL = ((469, 471), (474, 476))  # horizontal edge pairs of the two irises (iris_px.py order)
METHODS = ("R", "M1A", "M1Ah", "M2A", "M1B", "M2B", "M3B", "M4B", "M5B")
FAMILY_AB = ("M1A", "M1Ah", "M2A", "M1B", "M2B", "M3B", "M4B", "M5B")
B_SOURCES = {"M1B": "iris", "M2B": "ipd", "M3B": "face", "M4B": "box"}

_NAME = re.compile(r"^d(\d+)_(\d+)", re.IGNORECASE)


# ---------- names ----------
def photo_id(person: str, filename: str) -> str:
    """('child', 'd30_01.jpg') -> 'child_d30_1'."""
    m = _NAME.match(os.path.basename(filename))
    if not m:
        raise ValueError(f"file name does not follow dNN_xx: {os.path.basename(filename)!r}")
    return f"{person}_d{int(m.group(1))}_{int(m.group(2))}"


# ---------- measurements ----------
def _pt(landmarks, i: int, w: int, h: int) -> tuple[float, float]:
    return landmarks[i][0] * w, landmarks[i][1] * h


def landmark_dist_px(landmarks, pair: tuple[int, int], w: int, h: int) -> float | None:
    """Pixel distance between two landmarks, or None if there is no face."""
    if not landmarks or len(landmarks) <= max(pair):
        return None
    return math.dist(_pt(landmarks, pair[0], w, h), _pt(landmarks, pair[1], w, h))


def iris_horizontal_px(landmarks, w: int, h: int, pairs=IRIS_HORIZONTAL) -> float | None:
    """Mean over both eyes of the HORIZONTAL edge-to-edge iris distance only (M1Ah), px."""
    ds = [landmark_dist_px(landmarks, tuple(p), w, h) for p in pairs]
    return None if any(d is None for d in ds) else sum(ds) / len(ds)


def pairs_horizontal(landmarks, w: int, h: int, pairs=IRIS_HORIZONTAL) -> tuple[bool, list]:
    """Pre-registered sanity check for M1Ah (report only, never used to tune).

    Returns (all pairs have |dx| > |dy| in px, [(dx, dy) per pair]); (False, []) without a face."""
    if not landmarks or len(landmarks) <= max(max(p) for p in pairs):
        return False, []
    d = []
    for a, b in pairs:
        (xa, ya), (xb, yb) = _pt(landmarks, a, w, h), _pt(landmarks, b, w, h)
        d.append((xb - xa, yb - ya))
    return all(abs(dx) > abs(dy) for dx, dy in d), d


def normalise_px(px: float | None, img_w: int, ref_w: int) -> float | None:
    """px measured on an image of width img_w -> px on an image of width ref_w (plain resize)."""
    if px is None:
        return None
    if img_w <= 0 or ref_w <= 0:
        raise ValueError(f"widths must be > 0, got {img_w}, {ref_w}")
    return px * ref_w / img_w


def focal_px_from_exif(f35_mm: float, img_w: int, img_h: int, ref_w: int) -> float:
    """35 mm-equivalent focal length -> focal in px, diagonal convention, normalised to ref_w."""
    if not f35_mm or f35_mm <= 0:
        raise ValueError(f"FocalLengthIn35mmFilm must be > 0, got {f35_mm!r}")
    f_px = f35_mm / FILM_DIAG_MM * math.hypot(img_w, img_h)
    return normalise_px(f_px, img_w, ref_w)


# ---------- EXIF checks (pure: dicts in, problems out) ----------
def exif_problems(records: list[dict]) -> list[str]:
    """records: dicts with id, width, height (UPRIGHT size), f35, orientation (None if absent).

    Returns a list of problems; empty = OK. Rule 3: missing f35 -> stop."""
    problems = []
    for r in records:
        if r.get("f35") in (None, 0):
            problems.append(f"{r['id']}: FocalLengthIn35mmFilm missing")
        if r.get("orientation") in (2, 3, 4, 5, 7):
            problems.append(f"{r['id']}: EXIF Orientation = {r['orientation']} (mirrored / 180: not allowed)")
    by_person: dict[str, list[dict]] = {}
    for r in records:
        by_person.setdefault(r["id"].split("_d")[0], []).append(r)
    for person, rs in by_person.items():
        sizes = {(r["width"], r["height"]) for r in rs}
        if len(sizes) > 1:
            problems.append(f"{person}: photos differ in size {sorted(sizes)}")
        orients = {r.get("orientation") or 1 for r in rs}  # missing = 1
        if len(orients) > 1:
            problems.append(f"{person}: photos differ in Orientation {sorted(orients)}")
        f35s = {r.get("f35") for r in rs if r.get("f35")}
        if len(f35s) > 1:
            problems.append(f"{person}: photos differ in FocalLengthIn35mmFilm {sorted(f35s)}")
    return problems


# ---------- estimation ----------
def fit_family_b(records: list[dict], fit_person: str, fit_cm: float) -> dict:
    """K per Family B method from fit_person's photos at fit_cm where that method succeeded.

    records: dicts with person, true_cm, and normalised px (or None) under keys iris, ipd, face, box.
    Returns {"M1B": K or None, ...}; None = no successful fit photo (method then fails everywhere)."""
    fit = [r for r in records if r["person"] == fit_person and r["true_cm"] == fit_cm]
    out = {}
    for m, key in B_SOURCES.items():
        vals = [r[key] for r in fit if r.get(key)]
        out[m] = calibrate_iris_scale(fit_cm, vals) if vals else None
    return out


def own_scale(records: list[dict], person: str, calib_cm: float) -> float | None:
    """Reference R: the person's own reliable iris px at calib_cm -> scale (dist-002 method)."""
    vals = [r["iris"] for r in records if r["person"] == person and r["true_cm"] == calib_cm and r.get("iris")]
    return calibrate_iris_scale(calib_cm, vals) if vals else None


def estimate_all(records: list[dict], cfg: dict) -> list[dict]:
    """Pure core of dist-003. records: one dict per photo with
        id, person, true_cm, reason (None if MediaPipe gate passed), focal (normalised px or None),
        iris, iris_h, ipd, face (normalised px, None when the MediaPipe gate failed), box (normalised px or None).
    cfg: the parsed dist003_config.json.
    Returns rows: the record plus est[method] (cm or None), fail[method] (reason or None), role."""
    iris_cm = cfg["iris_mm"]["value"] / 10.0
    fit_cm = float(cfg["family_b"]["fit_distance_cm"])
    fit_person = cfg["family_b"]["fit_person"]
    ipd_cm = {p: cfg["ipd_mm"][v["ipd_key"]]["value"] / 10.0 for p, v in cfg["persons"].items()}

    k_b = fit_family_b(records, fit_person, fit_cm)
    scales = {p: own_scale(records, p, fit_cm) for p in cfg["persons"]}

    rows = []
    for r in records:
        est, fail = {}, {}
        mp_fail = r.get("reason")
        is_d40 = r["true_cm"] == fit_cm

        def put(m, value, why):
            est[m] = value
            fail[m] = None if value is not None else why

        # R: own-iris calibration, not defined on the calibration distance itself
        if is_d40:
            put("R", None, "calib")
        elif mp_fail:
            put("R", None, mp_fail)
        elif scales[r["person"]] is None:
            put("R", None, "no_calib")
        else:
            put("R", estimate_distance_from_scale(scales[r["person"]], r["iris"]), None)

        # Family A
        for m, key, size in (("M1A", "iris", iris_cm), ("M1Ah", "iris_h", iris_cm),
                             ("M2A", "ipd", ipd_cm[r["person"]])):
            if mp_fail:
                put(m, None, mp_fail)
            elif r.get("focal") is None:
                put(m, None, "no_exif")
            else:
                put(m, estimate_distance_cm(r["focal"], size, r[key]), None)

        # Family B
        for m, key in B_SOURCES.items():
            if m != "M4B" and mp_fail:
                put(m, None, mp_fail)
            elif not r.get(key):
                put(m, None, "no_box" if m == "M4B" else "no_measure")
            elif k_b[m] is None:
                put(m, None, "no_fit")
            else:
                put(m, k_b[m] / r[key], None)
        trio = [est[m] for m in ("M1B", "M2B", "M3B")]
        put("M5B", statistics.median(trio) if all(v is not None for v in trio) else None, "part_failed")

        role = []
        if is_d40:
            role.append("calib")
            if r["person"] == fit_person:
                role.append("fit")
        rows.append({**r, "est": est, "fail": fail, "role": "+".join(role)})
    return rows


# ---------- sets and metrics ----------
def main_set(rows: list[dict], fit_cm: float) -> list[dict]:
    return [r for r in rows if r["true_cm"] != fit_cm]


def common_set(rows: list[dict], methods=METHODS) -> list[dict]:
    """Photos where every method succeeded."""
    return [r for r in rows if all(r["est"][m] is not None for m in methods)]


def metrics(rows: list[dict], method: str, threshold_cm: float, tolerance_cm: float) -> dict:
    """Metrics of one method over rows; failures counted, never dropped silently."""
    ok = [(r["true_cm"], r["est"][method]) for r in rows if r["est"][method] is not None]
    out = {"n": len(rows), "failures": len(rows) - len(ok)}
    if not ok:
        out.update(mae_cm=None, bias_cm=None, max_abs_cm=None, within_pct=None,
                   false_too_close=0, false_ok=0)
        return out
    a = analyse(ok, threshold_cm, tolerance_cm)
    out.update(mae_cm=a["mae_cm"], bias_cm=a["bias_cm"],
               max_abs_cm=max(abs(e - t) for t, e in ok),
               within_pct=a["within_3cm_pct"],  # name in ruler_test; uses tolerance_cm
               false_too_close=a["false_too_close"], false_ok=a["false_ok"])
    return out


def mp_failed_yolo_found(rows: list[dict]) -> int:
    """Photos where MediaPipe found no face but YOLO found a box."""
    return sum(1 for r in rows if r.get("reason") == "no_face" and r.get("box"))


# ---------- config ----------
REQUIRED_YOLO = ("version", "torch_version", "weights_file", "weights_url", "weights_sha256", "weights_licence")


def config_problems(cfg: dict) -> list[str]:
    """Null/invalid required fields (the run refuses while any are present)."""
    problems = []
    for p, v in cfg["persons"].items():
        if v["ipd_key"] not in cfg["ipd_mm"]:
            problems.append(f"persons.{p}.ipd_key {v['ipd_key']!r} not in ipd_mm")
        elif not cfg["ipd_mm"][v["ipd_key"]].get("value"):
            problems.append(f"ipd_mm.{v['ipd_key']}.value is null")
    if cfg["family_b"]["fit_person"] not in cfg["persons"]:
        problems.append("family_b.fit_person is not a person")
    for k in REQUIRED_YOLO:
        if not cfg["yolo"].get(k):
            problems.append(f"yolo.{k} is null")
    return problems
