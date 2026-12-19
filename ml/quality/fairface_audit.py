"""Child-domain audit: does MediaPipe Face Landmarker see children's eyes as well as adults'? (task row in PROJECT.md)

On FairFace validation images (age bins are crowd-annotated), per age group:
  - detect_rate      share of images where a face with iris landmarks is found
  - iris_ok_rate     share where our iris check (ml/distance/iris_px.py) says reliable
  - closed_rate      share where max(eyeBlinkLeft, eyeBlinkRight) >= 0.30, the app's "closed" threshold
                     (most FairFace photos show open eyes, so this is mostly a FALSE "closed" rate, but some
                     photos really have closed eyes: report it as "flagged closed", not as an error rate)
  - iris_ratio       iris diameter / outer-eye-corner distance (median): a size check for the distance formula
Children vs adults: difference with a 95 % bootstrap CI over images.

NOT evidence about LOOKA on a phone: still photos, 224 px crops of Flickr faces, noisy age labels, no video.
Images are processed in memory only; nothing is saved but the numbers.
"""
from __future__ import annotations

import json
import math
import random
from typing import Iterable

from ml.distance.iris_px import iris_px_from_landmarks

AGE_LABELS = ["0-2", "3-9", "10-19", "20-29", "30-39", "40-49", "50-59", "60-69", "more than 70"]  # HF card class names
GROUPS = {"child_3_9": {"3-9"}, "teen_10_19": {"10-19"}, "adult_20_59": {"20-29", "30-39", "40-49", "50-59"}}
CLOSED_THR = 0.30  # BlendshapeBlinkDetector close threshold (decision 2026-11-21)
OUTER_CORNERS = (33, 263)


def group_of(age_label: str) -> str | None:
    for g, labels in GROUPS.items():
        if age_label in labels:
            return g
    return None


def record_from_result(landmarks, blendshapes: dict | None, width: int, height: int) -> dict:
    """One image -> numbers. landmarks: normalised (x, y) list for one face or None."""
    if not landmarks:
        return {"detected": False, "iris_ok": False, "blink": None, "iris_ratio": None}
    iris = iris_px_from_landmarks(landmarks, width, height)
    a, b = (landmarks[i] for i in OUTER_CORNERS)
    eye_span = math.dist((a[0] * width, a[1] * height), (b[0] * width, b[1] * height))
    blink = None
    if blendshapes:
        blink = max(blendshapes.get("eyeBlinkLeft", 0.0), blendshapes.get("eyeBlinkRight", 0.0))
    ratio = iris["iris_px"] / eye_span if iris["iris_px"] and eye_span > 0 else None
    return {"detected": len(landmarks) >= 478, "iris_ok": bool(iris["reliable"]), "blink": blink, "iris_ratio": ratio}


def _median(xs: list[float]) -> float | None:
    xs = sorted(xs)
    if not xs:
        return None
    m = len(xs) // 2
    return xs[m] if len(xs) % 2 else (xs[m - 1] + xs[m]) / 2


def metrics(recs: list[dict]) -> dict:
    n = len(recs)
    det = [r for r in recs if r["detected"]]
    blinks = [r["blink"] for r in det if r["blink"] is not None]
    ratios = [r["iris_ratio"] for r in det if r["iris_ratio"] is not None]
    return {
        "n": n,
        "detect_rate": len(det) / n if n else None,
        "iris_ok_rate": sum(r["iris_ok"] for r in recs) / n if n else None,
        "closed_rate": sum(b >= CLOSED_THR for b in blinks) / len(blinks) if blinks else None,
        "blink_median": _median(blinks),
        "iris_ratio_median": _median(ratios),
    }


def bootstrap_diff(a: list[dict], b: list[dict], key: str, reps: int = 1000, seed: int = 0) -> dict:
    """metric(a) - metric(b) with a 95 % percentile CI, resampling images within each group."""
    rng = random.Random(seed)
    point_a, point_b = metrics(a)[key], metrics(b)[key]
    if point_a is None or point_b is None:
        return {"diff": None, "ci95": None}
    diffs = []
    for _ in range(reps):
        ma = metrics([rng.choice(a) for _ in a])[key]
        mb = metrics([rng.choice(b) for _ in b])[key]
        if ma is not None and mb is not None:
            diffs.append(ma - mb)
    diffs.sort()
    lo, hi = diffs[int(0.025 * (len(diffs) - 1))], diffs[int(0.975 * (len(diffs) - 1))]
    return {"diff": point_a - point_b, "ci95": [lo, hi]}


def summarize(by_group: dict[str, list[dict]], reps: int = 1000) -> dict:
    out = {"groups": {g: metrics(r) for g, r in by_group.items()}, "child_minus_adult": {}}
    adult = by_group.get("adult_20_59", [])
    for g in ("child_3_9", "teen_10_19"):
        if by_group.get(g) and adult:
            out["child_minus_adult"][g] = {
                k: bootstrap_diff(by_group[g], adult, k, reps) for k in ("detect_rate", "iris_ok_rate", "closed_rate", "iris_ratio_median")
            }
    return out


def table(summary: dict) -> str:
    def f(v, pct=True):
        return "-" if v is None else (f"{100 * v:.1f} %" if pct else f"{v:.3f}")

    rows = ["| group | n | face found | iris reliable | flagged closed (>= 0.30) | iris / eye-span |", "|---|---|---|---|---|---|"]
    for g, m in summary["groups"].items():
        rows.append(f"| {g} | {m['n']} | {f(m['detect_rate'])} | {f(m['iris_ok_rate'])} | {f(m['closed_rate'])} | {f(m['iris_ratio_median'], False)} |")
    for g, d in summary["child_minus_adult"].items():
        parts = []
        for k, v in d.items():
            if v["diff"] is not None:
                parts.append(f"{k} {v['diff']:+.3f} (CI {v['ci95'][0]:+.3f} .. {v['ci95'][1]:+.3f})")
        rows.append(f"{g} - adult: " + "; ".join(parts))
    return "\n".join(rows)


def sample_by_group(items: Iterable[tuple[str, object]], per_group: int, seed: int = 0) -> dict[str, list]:
    """items = (age_label, image) pairs; reservoir-sample up to per_group images per group."""
    rng = random.Random(seed)
    seen: dict[str, int] = {}
    keep: dict[str, list] = {g: [] for g in GROUPS}
    for label, img in items:
        g = group_of(label)
        if g is None:
            continue
        seen[g] = seen.get(g, 0) + 1
        if len(keep[g]) < per_group:
            keep[g].append(img)
        else:
            j = rng.randrange(seen[g])
            if j < per_group:
                keep[g][j] = img
    return keep


def run(model_path: str, per_group: int = 1500, seed: int = 0, reps: int = 1000) -> dict:  # pragma: no cover - Colab
    import mediapipe as mp
    import numpy as np
    from datasets import load_dataset
    from mediapipe.tasks.python import BaseOptions, vision

    ds = load_dataset("HuggingFaceM4/FairFace", "0.25", split="validation")
    names = ds.features["age"].names
    picked = sample_by_group(((names[a], i) for i, a in enumerate(ds["age"])), per_group, seed)
    opts = vision.FaceLandmarkerOptions(base_options=BaseOptions(model_asset_path=model_path), running_mode=vision.RunningMode.IMAGE,
                                        num_faces=1, output_face_blendshapes=True)
    by_group: dict[str, list[dict]] = {}
    with vision.FaceLandmarker.create_from_options(opts) as lm:
        for g, idxs in picked.items():
            recs = []
            for i in idxs:
                pil = ds[int(i)]["image"].convert("RGB")
                arr = np.asarray(pil)
                res = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=arr))
                faces = res.face_landmarks
                lms = [(p.x, p.y) for p in faces[0]] if faces else None
                bs = {c.category_name: c.score for c in res.face_blendshapes[0]} if res.face_blendshapes else None
                recs.append(record_from_result(lms, bs, pil.width, pil.height))
            by_group[g] = recs
            print(f"  {g}: {len(recs)} images")
    out = summarize(by_group, reps)
    out["config"] = {"dataset": "HuggingFaceM4/FairFace 0.25 validation", "per_group": per_group, "seed": seed, "closed_thr": CLOSED_THR}
    return out


if __name__ == "__main__":  # pragma: no cover
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--per-group", type=int, default=1500)
    ap.add_argument("--out", default="fairface_audit.json")
    a = ap.parse_args()
    s = run(a.model, a.per_group)
    print(table(s))
    json.dump(s, open(a.out, "w"), indent=1)
