r"""blur-explore-001 (Task 4, 2026-11-23): EXPLORATION ONLY -- blur on a fixed-size face crop.

Same 15 quality-002 photos (one adult, A36 front camera, WhatsApp-compressed, 5 ok / 5 dark / 5 blurry,
labelled by eye before scores). The blur rule in rules.py was judged on these SAME photos, so anything
better here is a hypothesis to test on new photos, NOT evidence. rules.py is not changed.

Measures per photo:
  eye_var    = rules.py's eye-region Laplacian variance (as in quality-002, for reference)
  face_var   = Laplacian variance of the face box (min/max of all 478 landmarks, not padded), converted
               to gray and resized in memory to 128x128 (cv2.INTER_AREA); the crop is never saved
  jitter     = for photos of the same label taken in the same few seconds (taken as "same scene";
               NOT checked that the head did not move): landmark positions after removing translation
               and scale (normalised by the eye-corner distance 33-263), median distance between
               consecutive photos, in % of that eye-corner distance. Mixes real head motion with
               fitting noise.
Overlap summary per measure: ok range, blurry range, how many ok photos fall inside the blurry range
and vice versa, and the best single cut on these photos (in-sample, optimistic).

Locked test set: files listed for this folder (key = folder name, e.g. "sister_s2") in
ml/manifests/quality_real_split.json (ml/data_tools/make_locked_split.py) are SKIPPED by default.
--include-locked reads them too and prints a WARNING: results then touch the final test set.
A folder with no entry (e.g. quality-002's brother/, 5 per class, too few to lock 10) is read whole,
and the script says so.

Usage (D:\looka-venv, 8.3 short paths):
    python -m ml.quality.explore_face_blur --model <face_landmarker.task> --photos <root with ok/ dark/ blurry/>
        [--split ml/manifests/quality_real_split.json] [--include-locked]
"""
from __future__ import annotations

import glob
import os
import statistics
import sys

import cv2
import numpy as np

from ml.data_tools.make_locked_split import DEFAULT_MANIFEST, locked_files
from ml.distance import iris_px as ip
from ml.quality import rules as q

FACE_SIZE = 128
LABELS = ("ok", "dark", "blurry")
LOCKED_WARNING = ("WARNING: --include-locked: the LOCKED TEST SET is included. These numbers touch the "
                  "final test photos and must not be used to choose a rule or threshold.")


def select_files(photos_root: str, locked: dict[str, set[str]] | None, include_locked: bool = False):
    """Pure file selection. Returns ({label: [paths]}, {label: n skipped as locked})."""
    chosen, skipped = {}, {}
    for label in LABELS:
        paths = sorted(glob.glob(os.path.join(photos_root, label, "*")))
        lock = set() if (locked is None or include_locked) else locked.get(label, set())
        chosen[label] = [p for p in paths if os.path.basename(p) not in lock]
        skipped[label] = len(paths) - len(chosen[label])
    return chosen, skipped


def face_var(gray: np.ndarray, landmarks, size: int = FACE_SIZE) -> float | None:
    h, w = gray.shape
    xs = [p[0] * w for p in landmarks]
    ys = [p[1] * h for p in landmarks]
    x0, x1 = int(max(0, min(xs))), int(min(w, max(xs)))
    y0, y1 = int(max(0, min(ys))), int(min(h, max(ys)))
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None
    crop = cv2.resize(gray[y0:y1, x0:x1], (size, size), interpolation=cv2.INTER_AREA)
    return q.laplacian_var(crop)


def normalised_shape(landmarks, w, h) -> np.ndarray:
    pts = np.array([(x * w, y * h) for x, y in landmarks])
    iod = np.linalg.norm(pts[33] - pts[263])
    return (pts - pts.mean(axis=0)) / iod


def summary(name: str, ok: list[float], blurry: list[float]) -> None:
    lo_b, hi_b = min(blurry), max(blurry)
    lo_o, hi_o = min(ok), max(ok)
    ok_in = sum(1 for v in ok if v <= hi_b)
    bl_in = sum(1 for v in blurry if v >= lo_o)
    best = None
    for t in sorted(set(ok + blurry)):
        err = sum(1 for v in ok if v < t) + sum(1 for v in blurry if v >= t)
        if best is None or err < best[0]:
            best = (err, t)
    gap = lo_o - hi_b
    print(f"| {name} | {lo_o:.1f}–{hi_o:.1f} | {lo_b:.1f}–{hi_b:.1f} | {ok_in}/{len(ok)} | {bl_in}/{len(blurry)} | "
          f"{gap:+.1f} | {gap / statistics.median(ok) * 100:+.1f} % | {best[0]}/{len(ok) + len(blurry)} "
          f"(cut {best[1]:.1f}) |")


def main(argv=None) -> None:
    import argparse

    ap = argparse.ArgumentParser(description="face-crop blur exploration (quality-002 photos)")
    ap.add_argument("--model", required=True)
    ap.add_argument("--photos", required=True)
    ap.add_argument("--split", default=DEFAULT_MANIFEST, help="locked-split manifest (make_locked_split.py)")
    ap.add_argument("--include-locked", action="store_true",
                    help="also read the locked test files (prints a warning)")
    args = ap.parse_args(argv)

    person = os.path.basename(os.path.normpath(args.photos))
    locked = locked_files(args.split, person)
    if args.include_locked:
        print(LOCKED_WARNING)
        print(LOCKED_WARNING, file=sys.stderr)
    if locked is None:
        print(f"no locked split for '{person}' in {args.split}: all files are read")
    chosen, skipped = select_files(args.photos, locked, args.include_locked)
    if locked is not None and not args.include_locked:
        print(f"locked test set for '{person}' skipped: " + ", ".join(f"{k} {v}" for k, v in skipped.items()))

    rows = []
    for label in LABELS:
        for path in chosen[label]:
            gray = q.load_gray(path)
            lms, w, h = ip.detect_landmarks(path, args.model)
            r = {"label": label, "file": os.path.basename(path).replace("WhatsApp Image 2026-11-04 at ", ""),
                 "lms": lms, "w": w, "h": h, "eye": None, "face": None}
            if lms:
                crop = q.eye_region(gray, lms, w, h)
                r["eye"] = q.laplacian_var(crop) if crop is not None else None
                r["face"] = face_var(gray, lms)
                xs = [p[0] * w for p in lms]
                r["face_w"] = max(xs) - min(xs)
            rows.append(r)

    print(f"BLUR_VAR in rules.py (unchanged) = {q.BLUR_VAR}; face crop resized to {FACE_SIZE}x{FACE_SIZE}")
    print("| file | label | face box width px | eye_var | face_var 128 |\n|---|---|---|---|---|")
    for r in rows:
        f = lambda v: "-" if v is None else f"{v:.1f}"
        fw = f"{r['face_w']:.0f}" if r["lms"] else "- (no face)"
        print(f"| {r['file']} | {r['label']} | {fw} | {f(r['eye'])} | {f(r['face'])} |")

    def vals(label, key):
        return [r[key] for r in rows if r["label"] == label and r[key] is not None]

    n_ok, n_bl = len(vals("ok", "eye")), len(vals("blurry", "eye"))
    print(f"\nok vs blurry (n = {n_ok} ok / {n_bl} blurry with a face; in-sample, exploration only -- "
          f"for quality-002 the decision was made on these photos):")
    print("| measure | ok range | blurry range | ok inside blurry range | blurry inside ok range | "
          "gap (min ok - max blurry) | gap / median ok | best single cut errors |")
    print("|---|---|---|---|---|---|---|---|")
    for key, name in (("eye", "eye_var (rules.py)"), ("face", f"face_var {FACE_SIZE}")):
        ok, bl = vals("ok", key), vals("blurry", key)
        if ok and bl:
            summary(name, ok, bl)
        else:
            print(f"| {name} | missing values: ok n={len(ok)}, blurry n={len(bl)} |")
    for key in ("eye", "face"):
        d = vals("dark", key)
        if d:
            print(f"  dark photos, {key}: {min(d):.1f}–{max(d):.1f} (n={len(d)})")

    print("\nlandmark jitter between consecutive photos of the same label (% of eye-corner distance):")
    print("| label | pairs | median per pair | mean of medians |\n|---|---|---|---|")
    for label in LABELS:
        shapes = [normalised_shape(r["lms"], r["w"], r["h"]) for r in rows if r["label"] == label and r["lms"]]
        meds = []
        for a, b in zip(shapes, shapes[1:]):
            # remove scale too (head a little nearer/farther), then median point distance
            s = np.sqrt((a ** 2).sum() / (b ** 2).sum())
            meds.append(100 * float(np.median(np.linalg.norm(a - b * s, axis=1))))
        if meds:
            print(f"| {label} | {len(meds)} | {', '.join(f'{m:.2f}' for m in meds)} | {statistics.mean(meds):.2f} |")


if __name__ == "__main__":
    main()
