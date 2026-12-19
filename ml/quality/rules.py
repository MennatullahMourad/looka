"""Quality guard -- rules only (no model). PROJECT.md task "Quality rules + MRL reflection model".

Returns CONTRACT v0.1 fields: reliable (bool) + reason, using ONLY the v0.1 reasons
"dark" | "no_face" | "head_angle" | "blur".  "reflection" is left for the MRL model (not started).
iris_px.py's "too_small" is deliberately NOT a quality reason: it only blocks the distance reading.

Rule order (first failing rule sets reason): dark -> no_face -> head_angle -> blur.
- dark: mean brightness of the whole grayscale frame (checked first: in a dark frame face detection
  fails anyway, and "dark" is more useful to the child than "no face").
- no_face / head_angle: reused from ml/distance/iris_px.py (iris_px_from_landmarks). Its head_angle is a
  proxy (the two irises differ > 15 %), not a measured head angle.
- blur: variance of the Laplacian on the EYE REGION only (crop from eye-corner landmarks, in memory,
  never saved), so a blurry background does not count.

Privacy: frames and crops are never saved or logged here.
NOT validated: children, phone live video, glasses, real head angles, Kotlin app path.
"""
from __future__ import annotations

import cv2
import numpy as np

from ml.distance import iris_px as ip

# GUESS -- not from any source; tune once on a small hand-labelled set, check on a second set.
DARK_MEAN = 40.0   # mean gray level (0-255) below this -> "dark"
# GUESS -- not from any source; tune once on a small hand-labelled set, check on a second set.
BLUR_VAR = 100.0   # Laplacian variance of the eye region below this -> "blur"

EYE_CORNERS = (33, 133, 362, 263)  # MediaPipe Face Mesh eye corners (checked on real output 2026-11-02)
EYE_PAD = 0.5   # pad the eye box by 50 % of its width on each side (choice, not tuned)
MIN_CROP_PX = 3  # smaller crops: blur not checked (blur_var None)


def _check_gray(gray) -> np.ndarray:
    if not isinstance(gray, np.ndarray) or gray.ndim != 2 or gray.size == 0:
        raise ValueError("gray must be a non-empty 2-D numpy array (grayscale image)")
    return gray


def mean_brightness(gray: np.ndarray) -> float:
    """Mean gray level, 0-255."""
    return float(_check_gray(gray).mean())


def laplacian_var(gray: np.ndarray) -> float:
    """Variance of the Laplacian: low = few sharp edges = blurry."""
    g = _check_gray(gray)
    return float(cv2.Laplacian(g.astype(np.float64), cv2.CV_64F).var())


def eye_region(gray: np.ndarray, landmarks, width: int, height: int) -> np.ndarray | None:
    """Crop (in memory) the box around both eyes from the eye-corner landmarks, padded. None if too small."""
    g = _check_gray(gray)
    xs = [landmarks[i][0] * width for i in EYE_CORNERS]
    ys = [landmarks[i][1] * height for i in EYE_CORNERS]
    pad = EYE_PAD * (max(xs) - min(xs)) / 2  # half the both-eyes width ~ one eye width
    x0, x1 = int(max(0, min(xs) - pad)), int(min(width, max(xs) + pad))
    y0, y1 = int(max(0, min(ys) - pad)), int(min(height, max(ys) + pad))
    if x1 - x0 < MIN_CROP_PX or y1 - y0 < MIN_CROP_PX:
        return None
    return g[y0:y1, x0:x1]


def check_quality(gray: np.ndarray, landmarks) -> dict:
    """gray: 2-D uint8 frame; landmarks: normalised (x, y) points of one face from Face Landmarker, or None.

    Returns {"reliable": bool, "reason": str | None, "brightness": float, "blur_var": float | None}.
    """
    g = _check_gray(gray)
    height, width = g.shape
    out = {"reliable": False, "reason": None, "brightness": mean_brightness(g), "blur_var": None}

    if out["brightness"] < DARK_MEAN:
        out["reason"] = "dark"
        return out

    face = ip.iris_px_from_landmarks(landmarks, width, height)
    if face["reason"] in ("no_face", "head_angle"):  # "too_small" ignored here on purpose
        out["reason"] = face["reason"]
        return out

    crop = eye_region(g, landmarks, width, height)
    if crop is not None:
        out["blur_var"] = laplacian_var(crop)
        if out["blur_var"] < BLUR_VAR:
            out["reason"] = "blur"
            return out

    out["reliable"] = True
    return out


def load_gray(path: str) -> np.ndarray:
    """Read an image as grayscale; works with non-ASCII Windows paths (cv2.imread does not)."""
    data = np.fromfile(path, dtype=np.uint8)
    gray = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise ValueError(f"cannot read image: {path}")
    return gray


def main(argv=None) -> None:
    import argparse

    ap = argparse.ArgumentParser(description="Quality rules on photos -- dev only")
    ap.add_argument("--model", required=True, help="path to face_landmarker.task (outside git)")
    ap.add_argument("photos", nargs="+")
    args = ap.parse_args(argv)
    print("file\treliable\treason\tbrightness\tblur_var")
    for path in args.photos:
        landmarks, _, _ = ip.detect_landmarks(path, args.model)
        r = check_quality(load_gray(path), landmarks)
        bv = f"{r['blur_var']:.1f}" if r["blur_var"] is not None else "-"
        print(f"{path}\t{r['reliable']}\t{r['reason']}\t{r['brightness']:.1f}\t{bv}")


if __name__ == "__main__":
    main()
