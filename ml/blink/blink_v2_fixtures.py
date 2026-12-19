"""Fixtures for the phone (Kotlin) side of blink v2: the counting-rule fixture.

The Kotlin counter is tested against probability sequences whose expected blinks come from THIS Python code
(ml/blink/counting_eval.py, the same functions that chose the rule on MPEblink val). Synthetic, deterministic cases:
steady blinking, a face-loss gap, a baseline shift, flicker inside / outside the refractory period, too-short /
too-long runs, the start of a session. No real data, no faces.

Conventions (written into the json):
  * prob[i] = v2 blink probability aligned to frame i (the model's output for its target frame; on the phone it is
    available lookahead_frames later). null = no face on frame i: the frame is skipped (no prob, not added to the
    baseline history) and it ends the current run.
  * smoothing: mean of the last smooth_frames probs of the same run (1 = none).
  * baseline: median of the last baseline_window_frames SMOOTHED values of the same child, the current one included,
    across face-loss gaps (null frames are not counted); even count -> mean of the two middle values (numpy median).
  * x = smoothed - baseline. A region = consecutive non-null frames with x >= threshold (a null frame ends it).
  * refractory: inside one run, a region whose start - (end of the previous region, exclusive) <= refractory_frames
    is merged into the previous one. Never across a null gap.
  * after merging, a blink = a region of min_run_frames .. max_run_frames frames (end exclusive - start).
  * expected_blinks: start and end are frame indices of the sequence (null frames included in the numbering),
    end INCLUSIVE.

    python -m ml.blink.blink_v2_fixtures --out blink_v2_counting_fixture.json [--counting-json ml/runs/counting-00x.json --model base_soft]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ml.blink import counting_eval as ce

FPS = 15
LOOKAHEAD = 2


def expected_blinks(prob: list, rule) -> tuple[list[dict], float]:
    """Expected blinks of one sequence with the Python rule; also the smallest |x - threshold| (boundary safety)."""
    _, thr, w, refractory, min_len = rule
    p = np.array([np.nan if v is None else v for v in prob], np.float64)
    frames = np.flatnonzero(np.isfinite(p))
    rows = {"clip": np.array(["fixture"] * len(frames)), "person": np.zeros(len(frames), int), "frame": frames,
            "blink": np.zeros(len(frames), np.uint8)}
    prep = ce.prepare(rows)
    x = ce.baseline_x(p[frames], prep["runs"], w, prep["tracks"])
    by_run = ce.peak_events_by_run(prep, x, thr, refractory, min_len)
    ev = sorted(e for evs in by_run.values() for e in evs)
    return [{"start": int(frames[s]), "end": int(frames[e - 1])} for s, e in ev], float(np.min(np.abs(x - thr)))


def _blink(p, start, length, level=0.95):
    p[start:start + length] = level


def cases(rng: np.random.Generator) -> list[dict]:
    out = []

    def noise(n, base):
        return np.clip(base + rng.normal(0, 0.01, n), 0, 1)

    p = noise(600, 0.03)
    for s, n in [(40, 3), (95, 4), (150, 5), (210, 3), (270, 4), (330, 2), (400, 6), (470, 3), (530, 4)]:
        _blink(p, s, n)
    out.append(("steady", "9 normal blinks (2-6 frames) on a low resting level", p.tolist()))

    p = noise(500, 0.04).tolist()
    for s, n in [(50, 4), (120, 3), (197, 3), (260, 4), (330, 3)]:
        for i in range(s, s + n):
            p[i] = 0.95
    for i in range(200, 220):  # face lost for 20 frames: cuts the blink at 197..199 and sits right before 221
        p[i] = None
    for i in range(221, 224):  # starts 1 frame after the gap: a new blink, never merged across the gap
        p[i] = 0.95
    out.append(("face_loss_gap", "a 20-frame face-loss gap (frames 200-219) that cuts a blink; a blink right after the gap; "
                "baseline history kept across the gap", p))

    p = np.r_[noise(1000, 0.05), noise(1000, 0.40)]
    for s in range(60, 2000, 90):
        _blink(p, s, 4)
    out.append(("baseline_shift", "resting level jumps from 0.05 to 0.40 at frame 1000 (e.g. glare); the running median "
                "follows it over the next ~450 frames, so blinks of 0.95 stop counting once x = 0.95 - 0.40 < 0.70", p.tolist()))

    p = noise(300, 0.03)
    for a, gap in [(30, 1), (80, 2), (130, 3)]:  # two 3-frame regions separated by 1, 2, 3 low frames
        _blink(p, a, 3)
        _blink(p, a + 3 + gap, 3)
    out.append(("refractory", "pairs of 3-frame regions with 1 / 2 / 3 low frames between: merged when the gap <= 2", p.tolist()))

    p = noise(300, 0.03)
    _blink(p, 30, 1)
    _blink(p, 80, 15)
    _blink(p, 150, 16)
    _blink(p, 220, 2)
    out.append(("run_length", "1 frame (too short), 15 (kept), 16 (too long, dropped), 2 (kept)", p.tolist()))

    p = noise(120, 0.03)
    _blink(p, 2, 3)
    _blink(p, 40, 3)
    out.append(("session_start", "a blink at frame 2: the baseline has only a few values yet", p.tolist()))
    return out


def counting_fixture(rule, seed: int = 0) -> dict:
    if rule[0] != "peak":
        raise ValueError("the phone counter implements the 'peak' family")
    _, thr, w, refractory, min_len = rule
    rng = np.random.default_rng(seed)
    data = []
    for name, desc, prob in cases(rng):
        prob = [None if v is None else round(float(np.float32(v)), 6) for v in prob]  # float32-exact values in the json
        exp, margin = expected_blinks(prob, rule)
        if margin < 1e-4:
            raise ValueError(f"{name}: a value of x lies within 1e-4 of the threshold (float rounding could flip it)")
        data.append({"name": name, "description": desc, "prob": prob, "expected_blinks": exp,
                     "min_abs_x_minus_threshold": round(margin, 6)})
    return {
        "rule": {"family": "peak", "fps": FPS, "lookahead_frames": LOOKAHEAD, "threshold": float(thr),
                 "smooth_frames": int(w), "baseline_window_frames": ce.BASE_WIN, "refractory_frames": int(refractory),
                 "min_run_frames": int(min_len), "max_run_frames": int(ce.MAX_RUN)},
        "conventions": __doc__.split("Conventions (written into the json):")[1].split("python -m")[0].strip(),
        "cases": data,
    }


def _rot(pitch_deg: float, yaw_deg: float, roll_deg: float) -> np.ndarray:
    """4x4 matrix R = Rz(roll) Ry(yaw) Rx(pitch) (+ a translation), as blink_features.pitch_yaw reads it."""
    p, y, r = np.radians([pitch_deg, yaw_deg, roll_deg])
    rx = np.array([[1, 0, 0], [0, np.cos(p), -np.sin(p)], [0, np.sin(p), np.cos(p)]])
    ry = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
    rz = np.array([[np.cos(r), -np.sin(r), 0], [np.sin(r), np.cos(r), 0], [0, 0, 1]])
    m = np.eye(4)
    m[:3, :3] = rz @ ry @ rx
    m[:3, 3] = (1.5, -2.0, -40.0)
    return m


def landmark_fixture(seed: int = 0) -> dict:
    """Landmarks (MediaPipe 478-point mesh, image PIXELS) -> the 7 raw numbers the student uses, computed by
    ml/common/blink_features.py (the code that made every training row). Blendshapes and the transformation matrix
    are MediaPipe outputs; the matrix gives pitch / yaw. Synthetic points, deterministic."""
    from ml.common import blink_features as bf

    rng = np.random.default_rng(seed)
    out = []
    for name, (W, H), open_, angles in [("open_640x480", (640, 480), 1.0, (-8.0, 12.0, 3.0)),
                                        ("closed_640x480", (640, 480), 0.12, (5.0, -4.0, 0.0)),
                                        ("open_1280x720_turned", (1280, 720), 0.9, (-15.0, 28.0, -6.0))]:
        pts = np.c_[rng.uniform(0.2 * W, 0.8 * W, 478), rng.uniform(0.2 * H, 0.8 * H, 478)]
        s = W / 640
        for idx, cx in ((bf.EAR_RIGHT, 0.40 * W), (bf.EAR_LEFT, 0.60 * W)):
            cy, half = 0.42 * H, 28 * s
            h = 9 * s * open_ * (1.0 if idx == bf.EAR_RIGHT else 0.8)  # the two eyes differ, so a left / right swap is caught
            right_eye = idx == bf.EAR_RIGHT
            p1x, p4x = (cx - half, cx + half) if right_eye else (cx - half, cx + half)
            pts[idx[0]] = (p1x, cy + rng.normal(0, 0.5))
            pts[idx[3]] = (p4x, cy + rng.normal(0, 0.5))
            pts[idx[1]] = (cx - 0.35 * half, cy - h)
            pts[idx[2]] = (cx + 0.35 * half, cy - h * 1.05)
            pts[idx[4]] = (cx + 0.35 * half, cy + h * 0.95)
            pts[idx[5]] = (cx - 0.35 * half, cy + h)
        for (a, b), cx in ((bf.IRIS_RIGHT_H, 0.40 * W), (bf.IRIS_LEFT_H, 0.60 * W)):
            d = (11.5 if a == bf.IRIS_RIGHT_H[0] else 10.5) * s + rng.normal(0, 0.3)
            pts[a] = (cx - d / 2, 0.42 * H)
            pts[b] = (cx + d / 2, 0.42 * H + 0.4)
        mat = _rot(*angles)
        bs = {"eyeBlinkLeft": round(float(1 - open_ * 0.9), 4), "eyeBlinkRight": round(float(1 - open_ * 0.85), 4)}
        pitch, yaw = bf.pitch_yaw(mat)
        raw = {"ear_left": bf.ear(pts, bf.EAR_LEFT), "ear_right": bf.ear(pts, bf.EAR_RIGHT), "bs_left": bs["eyeBlinkLeft"],
               "bs_right": bs["eyeBlinkRight"], "pitch": pitch, "yaw": yaw, "iris_px": bf.iris_px(pts)}
        transformed = [raw["ear_left"], raw["ear_right"], raw["bs_left"], raw["bs_right"], raw["pitch"] / 30, raw["yaw"] / 30,
                       float(np.log(raw["iris_px"]))]
        out.append({"name": name, "image_width": W, "image_height": H,
                    "landmarks_px": np.round(pts, 4).tolist(), "blendshapes": bs, "transformation_matrix": mat.round(8).tolist(),
                    "expected_raw": {k: float(v) for k, v in raw.items()}, "expected_raw_transformed": transformed})
    # expected values from the rounded points actually written (what the phone will read)
    for c in out:
        pts = np.asarray(c["landmarks_px"], dtype=np.float32).astype(np.float64)
        mat = np.asarray(c["transformation_matrix"])
        pitch, yaw = bf.pitch_yaw(mat)
        r = c["expected_raw"]
        r.update(ear_left=bf.ear(pts, bf.EAR_LEFT), ear_right=bf.ear(pts, bf.EAR_RIGHT), iris_px=bf.iris_px(pts), pitch=pitch, yaw=yaw)
        c["expected_raw_transformed"] = [r["ear_left"], r["ear_right"], r["bs_left"], r["bs_right"], r["pitch"] / 30, r["yaw"] / 30,
                                         float(np.log(r["iris_px"]))]
    return {
        "raw_order": ["ear_left", "ear_right", "bs_left", "bs_right", "pitch", "yaw", "iris_px"],
        "coordinates": "landmark (x, y) in PIXELS of the image MediaPipe analysed: x = landmark.x * width, y = landmark.y * height "
                       "(normalised coordinates are NOT used: on a non-square image they change EAR). 2-D only (z ignored).",
        "ear": {"formula": "(|p2 - p6| + |p3 - p5|) / (2 |p1 - p4|); NaN if |p1 - p4| <= 1e-9",
                "left_indices_p1_to_p6": list(bf.EAR_LEFT), "right_indices_p1_to_p6": list(bf.EAR_RIGHT),
                "note": "left = the subject's left eye"},
        "iris_px": {"formula": "mean of the two horizontal iris diameters |p(a) - p(b)| in pixels",
                    "right_pair": list(bf.IRIS_RIGHT_H), "left_pair": list(bf.IRIS_LEFT_H), "needs": "the 478-point mesh (iris)",
                    "note": "depends on the image size MediaPipe sees; training videos were mostly 480p-1080p"},
        "blendshapes": "bs_left = eyeBlinkLeft, bs_right = eyeBlinkRight, as MediaPipe gives them",
        "pitch_yaw": {"from": "MediaPipe facial transformation matrix (4x4), R = Rz(roll) Ry(yaw) Rx(pitch)",
                      "pitch": "degrees(atan2(R[2][1], R[2][2]))", "yaw": "degrees(atan2(-R[2][0], hypot(R[2][1], R[2][2])))"},
        "transform": "raw_transformed = [ear_left, ear_right, bs_left, bs_right, pitch / 30, yaw / 30, ln(iris_px)]",
        "computed_in": "float32 inputs, float64 arithmetic",
        "cases": out,
    }


def rule_from_counting_json(path: Path, model: str) -> tuple:
    res = json.loads(Path(path).read_text())["results"][model]
    return tuple(res["final_rule"])


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=Path("blink_v2_counting_fixture.json"))
    ap.add_argument("--counting-json", type=Path, default=None, help="take the final rule of --model from this run")
    ap.add_argument("--model", default="base_soft")
    ap.add_argument("--rule", default="peak,0.70,1,2,2", help="family,threshold,smooth,refractory,min_run (if no json)")
    ap.add_argument("--landmarks-out", type=Path, default=None, help="also write the landmarks -> 7 raw numbers fixture")
    a = ap.parse_args(argv)
    if a.counting_json:
        rule = rule_from_counting_json(a.counting_json, a.model)
    else:
        f, t, w, r, n = a.rule.split(",")
        rule = (f, float(t), int(w), int(r), int(n))
    fx = counting_fixture(rule)
    a.out.write_text(json.dumps(fx, indent=1))
    for c in fx["cases"]:
        print(f"{c['name']}: {len(c['prob'])} frames, {len(c['expected_blinks'])} blinks expected")
    print(f"rule {fx['rule']} -> {a.out}")
    if a.landmarks_out:
        lf = landmark_fixture()
        a.landmarks_out.write_text(json.dumps(lf, indent=1))
        print(f"landmark fixture: {len(lf['cases'])} cases -> {a.landmarks_out}")
    return fx


if __name__ == "__main__":
    main()
