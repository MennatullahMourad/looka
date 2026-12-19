"""Iris diameter in pixels from MediaPipe Face Landmarker landmarks (dev script, photos only).

Feeds ml/distance/distance.py:
    calibration photos -> measure_iris_px -> reliable values -> calibrate_iris_scale(known_cm, samples)
    test photo         -> measure_iris_px -> estimate_distance_from_scale(scale, iris_px)

Landmarks: Face Landmarker returns 478 normalised (x, y) points; with iris refinement
468-472 = one iris (centre, then 4 edge points) and 473-477 = the other iris.
The edge-point order (469..472 / 474..477 = right, top, left, bottom in image terms)
is taken from MediaPipe's iris landmark layout -- re-check against the model docs.
Because we average the two diameters per eye, the exact order of opposite pairs matters
(469<->471, 470<->472), not which one is "left".

Privacy: frames are never saved or logged here. Test photos live in ml/data/ (gitignored).
NOT validated on a real phone yet; limits below are guesses.

CLI (needs mediapipe in D:\\looka-venv and the model file, both outside git):
    D:\\looka-venv\\Scripts\\python -m ml.distance.iris_px --model ml/data/models/face_landmarker.task PHOTO...
"""
from __future__ import annotations

import math

# GUESS -- tune on real photos; not from any source.
MAX_EYE_MISMATCH = 0.15  # the two eyes' diameters may differ by at most 15 % (else head_angle)
# GUESS -- tune on real photos; not from any source.
MIN_IRIS_PX = 8.0        # smaller irises are too noisy to trust

# Iris landmark indices (centre, edge_a, edge_b, edge_c, edge_d); pairs a<->c and b<->d are opposite.
IRIS_A = (468, 469, 470, 471, 472)
IRIS_B = (473, 474, 475, 476, 477)
N_LANDMARKS_WITH_IRIS = 478


def _px(lm, width: int, height: int) -> tuple[float, float]:
    """Normalised landmark (x, y in 0..1) -> pixel coordinates."""
    return lm[0] * width, lm[1] * height


def eye_diameter_px(landmarks, idx: tuple[int, ...], width: int, height: int) -> float:
    """Mean of the horizontal and vertical edge-to-edge distances of one iris, in px."""
    _, a, b, c, d = idx
    pa, pb, pc, pd = (_px(landmarks[i], width, height) for i in (a, b, c, d))
    return (math.dist(pa, pc) + math.dist(pb, pd)) / 2


def iris_px_from_landmarks(landmarks, width: int, height: int) -> dict:
    """landmarks: sequence of (x, y) normalised points for ONE face, or None if no face.

    Returns {"iris_px": float | None, "reliable": bool, "reason": str | None}.
    reason is one of "no_face", "head_angle", "too_small".
    """
    if width <= 0 or height <= 0:
        raise ValueError(f"image size must be > 0, got {width}x{height}")
    if not landmarks or len(landmarks) < N_LANDMARKS_WITH_IRIS:
        return {"iris_px": None, "reliable": False, "reason": "no_face"}

    da = eye_diameter_px(landmarks, IRIS_A, width, height)
    db = eye_diameter_px(landmarks, IRIS_B, width, height)
    iris = (da + db) / 2

    if iris <= 0 or min(da, db) <= 0:
        return {"iris_px": None, "reliable": False, "reason": "no_face"}
    # Eyes differ a lot -> head turned (one iris foreshortened) or a bad fit.
    if abs(da - db) / max(da, db) > MAX_EYE_MISMATCH:
        return {"iris_px": iris, "reliable": False, "reason": "head_angle"}
    # "too_small" is TEMPORARY and NOT in CONTRACT.md yet (v0.1 reasons: no_face,
    # head_angle, dark, blur, reflection) -- agree with Menna before the app uses it.
    if iris < MIN_IRIS_PX:
        return {"iris_px": iris, "reliable": False, "reason": "too_small"}
    return {"iris_px": iris, "reliable": True, "reason": None}


def detect_landmarks(image_path: str, model_path: str):
    """Run Face Landmarker (IMAGE mode) on one photo. Needs mediapipe.

    Returns (landmarks, width, height); landmarks = list of normalised (x, y) for one face, or None.
    """
    import mediapipe as mp  # imported here so the unit tests do not need mediapipe
    from mediapipe.tasks.python import BaseOptions, vision

    options = vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=model_path),
        running_mode=vision.RunningMode.IMAGE,
        num_faces=1,
    )
    with vision.FaceLandmarker.create_from_options(options) as landmarker:
        image = mp.Image.create_from_file(image_path)
        result = landmarker.detect(image)
    faces = result.face_landmarks
    landmarks = [(p.x, p.y) for p in faces[0]] if faces else None
    return landmarks, image.width, image.height


def measure_iris_px(image_path: str, model_path: str) -> dict:
    """Run Face Landmarker (IMAGE mode) on one photo and measure the iris. Needs mediapipe."""
    landmarks, width, height = detect_landmarks(image_path, model_path)
    return iris_px_from_landmarks(landmarks, width, height)


def main(argv=None) -> None:
    import argparse

    ap = argparse.ArgumentParser(description="Iris diameter (px) from photos -- dev only")
    ap.add_argument("--model", required=True, help="path to face_landmarker.task (outside git)")
    ap.add_argument("photos", nargs="+")
    args = ap.parse_args(argv)
    for path in args.photos:
        r = measure_iris_px(path, args.model)
        px = f"{r['iris_px']:.2f}" if r["iris_px"] is not None else "-"
        print(f"{path}\tiris_px={px}\treliable={r['reliable']}\treason={r['reason']}")


if __name__ == "__main__":
    main()
