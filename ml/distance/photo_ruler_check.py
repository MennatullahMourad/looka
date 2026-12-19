"""Ruler check on still photos: calibrate with the person's own iris, estimate the other photos.

Photos are named dNN_xx.<ext>, NN = true distance in cm (ruler, camera to eye), e.g. d40_02.jpg.
Steps:
  1. measure the iris (px) in every photo with ml/distance/iris_px.py (MediaPipe Face Landmarker);
  2. calibrate with the reliable photos at --calib-cm only (calibrate_iris_scale);
  3. estimate every other reliable photo (estimate_distance_from_scale);
  4. ml/distance/ruler_test.analyse on (true_cm, estimated_cm).
Optional (--fallback-ref-dir): the pre-calibration case of CONTRACT §5.2. The focal length comes
from another person's photos at --calib-cm, ASSUMING that person's iris = --fallback-iris-cm
(default 1.17 cm adult average); it is scaled by image width if the two photo sets differ in size.

Privacy: frames are never saved or logged; photos stay in ml/data/ (gitignored). The 15 % / 8 px
limits in iris_px.py are used as they are. Not validated for live video or the Kotlin path.

CLI (needs mediapipe, e.g. D:\\looka-venv; MediaPipe cannot open non-ASCII Windows paths -> use
the 8.3 short path):
    python -m ml.distance.photo_ruler_check --photos DIR --model face_landmarker.task --calib-cm 40
        [--fallback-ref-dir DIR] [--fallback-iris-cm 1.17]
"""
from __future__ import annotations

import os
import re
import statistics

from ml.distance.distance import (calibrate_focal_px, calibrate_iris_scale,
                                  estimate_distance_cm, estimate_distance_from_scale)
from ml.distance.ruler_test import analyse

ADULT_IRIS_CM = 1.17  # adult average used by the Kotlin plugin before calibrate(); not for children
PHOTO_EXTS = (".jpg", ".jpeg", ".png")
_NAME = re.compile(r"^d(\d+)_[^.]+\.", re.IGNORECASE)


def true_cm_from_name(filename: str) -> float | None:
    """'d40_02.jpg' -> 40.0 (also 'd40_02.jpg.jpeg'); None if the name does not follow dNN_xx."""
    m = _NAME.match(os.path.basename(filename))
    return float(m.group(1)) if m else None


def list_photos(folder: str) -> list[str]:
    """Photo files named dNN_xx in folder, sorted by name."""
    return sorted(os.path.join(folder, f) for f in os.listdir(folder)
                  if f.lower().endswith(PHOTO_EXTS) and true_cm_from_name(f) is not None)


def measure_photo(path: str, model_path: str) -> dict:
    """iris_px result + file name, true distance and image width. Needs mediapipe."""
    from ml.distance.iris_px import detect_landmarks, iris_px_from_landmarks

    landmarks, width, height = detect_landmarks(path, model_path)
    r = iris_px_from_landmarks(landmarks, width, height)
    r.update(file=os.path.basename(path), true_cm=true_cm_from_name(path), width=width)
    return r


def fallback_focal_px(ref_records: list[dict], calib_cm: float, iris_cm: float) -> tuple[float, int]:
    """Focal (px) from another person's reliable photos at calib_cm, assuming their iris = iris_cm.

    Returns (focal_px, image width of those photos)."""
    ok = [r for r in ref_records if r["reliable"] and r["true_cm"] == calib_cm]
    if not ok:
        raise ValueError(f"no reliable reference photo at {calib_cm} cm")
    widths = {r["width"] for r in ok}
    if len(widths) != 1:
        raise ValueError(f"reference photos have different widths: {sorted(widths)}")
    median_px = statistics.median(r["iris_px"] for r in ok)
    return calibrate_focal_px(calib_cm, iris_cm, median_px), widths.pop()


def evaluate(records: list[dict], calib_cm: float, fallback: tuple[float, int] | None = None,
             fallback_iris_cm: float = ADULT_IRIS_CM) -> dict:
    """Pure part (no mediapipe). records: dicts with file, true_cm, iris_px, reliable, reason, width.

    fallback: (focal_px, width of the photos it came from) or None.
    Returns {"scale", "calib_files", "rows", "calibrated", "fallback_test", "fallback_all"}."""
    calib = [r for r in records if r["reliable"] and r["true_cm"] == calib_cm]
    if not calib:
        raise ValueError(f"no reliable photo at the calibration distance {calib_cm} cm")
    scale = calibrate_iris_scale(calib_cm, [r["iris_px"] for r in calib])
    calib_ids = {id(r) for r in calib}

    rows, pairs, fb_test, fb_all = [], [], [], []
    for r in records:
        row = {k: r[k] for k in ("file", "iris_px", "reliable", "reason", "true_cm")}
        row.update(calibration=id(r) in calib_ids, estimated_cm=None, error_cm=None,
                   fallback_cm=None, fallback_error_cm=None)
        if r["reliable"]:
            if not row["calibration"]:
                est = estimate_distance_from_scale(scale, r["iris_px"])
                row.update(estimated_cm=est, error_cm=est - r["true_cm"])
                pairs.append((r["true_cm"], est))
            if fallback is not None:
                focal, ref_width = fallback
                fb = estimate_distance_cm(focal * r["width"] / ref_width, fallback_iris_cm, r["iris_px"])
                row.update(fallback_cm=fb, fallback_error_cm=fb - r["true_cm"])
                fb_all.append((r["true_cm"], fb))
                if not row["calibration"]:
                    fb_test.append((r["true_cm"], fb))
        rows.append(row)

    return {
        "scale": scale,
        "calib_files": [r["file"] for r in calib],
        "rows": rows,
        "calibrated": analyse(pairs) if pairs else None,
        "fallback_test": analyse(fb_test) if fb_test else None,
        "fallback_all": analyse(fb_all) if fb_all else None,
    }


def _fmt(v) -> str:
    return "-" if v is None else f"{v:.2f}"


def main(argv=None) -> None:
    import argparse

    ap = argparse.ArgumentParser(description="Ruler check on still photos named dNN_xx (dev only)")
    ap.add_argument("--photos", required=True, help="folder with dNN_xx photos (keep it under ml/data/)")
    ap.add_argument("--model", required=True, help="path to face_landmarker.task (outside git)")
    ap.add_argument("--calib-cm", type=float, required=True, help="calibration distance, e.g. 40")
    ap.add_argument("--fallback-ref-dir", help="other person's dNN_xx photos for the focal length")
    ap.add_argument("--fallback-iris-cm", type=float, default=ADULT_IRIS_CM,
                    help="iris size assumed for the reference person and the fallback (default 1.17)")
    args = ap.parse_args(argv)

    records = [measure_photo(p, args.model) for p in list_photos(args.photos)]
    print("image widths:", sorted({r["width"] for r in records}))
    fallback = None
    if args.fallback_ref_dir:
        ref = [measure_photo(p, args.model) for p in list_photos(args.fallback_ref_dir)]
        fallback = fallback_focal_px(ref, args.calib_cm, args.fallback_iris_cm)
        print(f"fallback focal_px = {fallback[0]:.1f} (reference width {fallback[1]}, "
              f"assumes the reference iris = {args.fallback_iris_cm} cm)")

    res = evaluate(records, args.calib_cm, fallback, args.fallback_iris_cm)
    print(f"calibration photos: {res['calib_files']}  scale_px_cm = {res['scale']:.2f}")
    print("file\tiris_px\treliable\treason\ttrue_cm\testimated_cm\terror_cm\tfallback_cm\tfallback_error_cm")
    for row in res["rows"]:
        tag = " (calibration)" if row["calibration"] else ""
        print(f"{row['file']}{tag}\t{_fmt(row['iris_px'])}\t{row['reliable']}\t{row['reason']}\t"
              f"{row['true_cm']:.0f}\t{_fmt(row['estimated_cm'])}\t{_fmt(row['error_cm'])}\t"
              f"{_fmt(row['fallback_cm'])}\t{_fmt(row['fallback_error_cm'])}")
    print("ruler_test, own-iris calibration (test photos):", res["calibrated"])
    if fallback is not None:
        print(f"ruler_test, {args.fallback_iris_cm} cm fallback (same test photos):", res["fallback_test"])
        print(f"ruler_test, {args.fallback_iris_cm} cm fallback (all reliable photos):", res["fallback_all"])


if __name__ == "__main__":
    main()
