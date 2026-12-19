"""Calibrate teacher2-002 and teacher3-001 on MPEblink val, then measure their agreement on blinks in RLDD.

Why: the teachers were trained with pos_weight ~12, so their raw probabilities are too high (best thresholds on
MPEblink val were ~0.85-0.88, not 0.5). Pseudo-labels need probabilities that mean what they say.

1. Score MPEblink val (human labels) with both teachers.
2. Two calibrators per teacher: Platt (sigmoid(a * logit + b), 2 numbers) and isotonic (monotone steps, PAV).
   Each is judged 2-fold BY CLIP (fit on half of the clips, measured on the other half): log loss, Brier, ECE.
   The one with the lower held-out log loss is kept, then refitted on all of val. Both are monotone, so PR-AUC and
   frame ranking do not change.
3. Apply it to the RLDD teacher scores (ml/data/processed/rldd_v2/scores/, from score_rldd.py) and report, at a
   calibrated 0.5: blink % per teacher, frame agreement on blinks (Jaccard, Cohen's kappa), event agreement
   (event F1 of teacher3 events against teacher2 events) and how many frames both teachers are confident about.
Writes ml/checkpoints/teacher_calibration.json (used by the pseudo-label step) and ml/runs/calibration-001.json.
Note: the 2-4 calibration numbers are fitted on MPEblink val, which is also where the student is selected later;
this small reuse is stated in the report. Test splits are not read.

    python -u -m ml.blink.calibrate_teachers --mpeblink ml/data/processed/mpeblink --t2 ml/checkpoints/teacher2-002.pt --t3 ml/checkpoints/teacher3-001.pt
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ml.blink import score_rldd as sr
from ml.blink import teacher2 as t2
from ml.blink import teacher3 as t3
from ml.common import metrics as m

ROOT = Path(__file__).resolve().parents[2]
EPS = 1e-6


# ------------------------------------------------------------------ calibrators
def _logit(p):
    p = np.clip(np.asarray(p, np.float64), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def fit_platt(p, y, iters: int = 50) -> dict:
    """a, b of sigmoid(a * logit(p) + b) by Newton steps on the log loss (2 parameters, no regularisation)."""
    x, y = _logit(p), np.asarray(y, np.float64)
    a, b = 1.0, 0.0
    for _ in range(iters):
        q = 1 / (1 + np.exp(-np.clip(a * x + b, -50, 50)))
        g = np.array([np.sum((q - y) * x), np.sum(q - y)])
        w = q * (1 - q) + 1e-12
        H = np.array([[np.sum(w * x * x), np.sum(w * x)], [np.sum(w * x), np.sum(w)]]) + 1e-9 * np.eye(2)
        step = np.linalg.solve(H, g)
        a, b = a - step[0], b - step[1]
        if np.abs(step).max() < 1e-9:
            break
    return {"method": "platt", "a": float(a), "b": float(b)}


def fit_isotonic(p, y) -> dict:
    """Pool-adjacent-violators on p sorted ascending; stored as knots (x = block mean of p, y = block mean of y)."""
    order = np.argsort(p, kind="mergesort")
    xs, ys = np.asarray(p, np.float64)[order], np.asarray(y, np.float64)[order]
    val, wt, xm = [], [], []
    for xv, yv in zip(xs, ys):
        val.append(yv), wt.append(1.0), xm.append(xv)
        while len(val) > 1 and val[-2] > val[-1]:
            w = wt[-2] + wt[-1]
            v = (val[-2] * wt[-2] + val[-1] * wt[-1]) / w
            x_ = (xm[-2] * wt[-2] + xm[-1] * wt[-1]) / w
            val[-2:], wt[-2:], xm[-2:] = [v], [w], [x_]
    return {"method": "isotonic", "x": [float(v) for v in xm], "y": [float(v) for v in val]}


def apply_cal(cal: dict, p) -> np.ndarray:
    p = np.asarray(p, np.float64)
    if cal["method"] == "platt":
        return 1 / (1 + np.exp(-np.clip(cal["a"] * _logit(p) + cal["b"], -50, 50)))
    if cal["method"] == "isotonic":
        return np.clip(np.interp(p, cal["x"], cal["y"]), 0.0, 1.0)
    raise ValueError(cal["method"])


def fit(method: str, p, y) -> dict:
    return fit_platt(p, y) if method == "platt" else fit_isotonic(p, y)


def scores_of(q, y, bins: int = 15) -> dict:
    q, y = np.clip(np.asarray(q, np.float64), EPS, 1 - EPS), np.asarray(y, np.float64)
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(q, edges) - 1, 0, bins - 1)
    ece = sum(abs(q[idx == k].mean() - y[idx == k].mean()) * np.mean(idx == k) for k in range(bins) if np.any(idx == k))
    return {"log_loss": float(-np.mean(y * np.log(q) + (1 - y) * np.log(1 - q))), "brier": float(np.mean((q - y) ** 2)),
            "ece": float(ece), "mean_p": float(q.mean()), "blink_rate": float(y.mean())}


def two_fold_by_clip(clips, p, y, method: str) -> dict:
    """Fit on half of the clips, measure on the other half, both ways; returns the pooled held-out scores."""
    u = np.unique(clips)
    half = np.isin(clips, u[::2])
    q = np.empty(len(p))
    for fit_mask in (half, ~half):
        q[~fit_mask] = apply_cal(fit(method, p[fit_mask], y[fit_mask]), p[~fit_mask])
    return scores_of(q, y)


def choose(clips, p, y) -> tuple[dict, dict]:
    held = {"raw": scores_of(p, y), **{k: two_fold_by_clip(clips, p, y, k) for k in ("platt", "isotonic")}}
    best = min(("platt", "isotonic"), key=lambda k: held[k]["log_loss"])
    return fit(best, p, y), held


# ------------------------------------------------------------------ RLDD agreement
def _events(binary, slot) -> list:
    ev = []
    new = np.ones(len(slot), bool)
    new[1:] = slot[1:] != slot[:-1] + 1
    starts = np.flatnonzero(new)
    for a, b in zip(starts, np.r_[starts[1:], len(slot)]):
        ev += [(s + a, e + a) for s, e in m.events_from_frames(binary[a:b])]
    return ev


def rldd_agreement(score_dir: Path, cal2: dict, cal3: dict, conf: float = 0.8) -> dict:
    files = sorted(p for p in score_dir.glob("*.npz"))
    if not files:
        raise SystemExit(f"no RLDD score files in {score_dir}: run ml.blink.score_rldd first")
    n = b2 = b3 = both = either = sure = 0
    tp = fp = fn = 0
    for f in files:
        with np.load(f) as z:
            q2, q3 = apply_cal(cal2, z["p_t2"]), apply_cal(cal3, z["p_t3"])
            person, slot = z["person"], z["slot"].astype(np.int64)
        a, c = q2 >= 0.5, q3 >= 0.5
        n += len(a); b2 += a.sum(); b3 += c.sum(); both += (a & c).sum(); either += (a | c).sum()
        sure += (((q2 >= conf) & (q3 >= conf)) | ((q2 <= 1 - conf) & (q3 <= 1 - conf))).sum()
        for pid in np.unique(person):
            s = person == pid
            ev = m.event_overlap_metrics(_events(a[s].astype(np.int8), slot[s]), _events(c[s].astype(np.int8), slot[s]))
            tp += ev.get("tp", 0); fp += ev.get("fp", 0); fn += ev.get("fn", 0)
    po = 1 - (b2 + b3 - 2 * both) / n
    pa, pc = b2 / n, b3 / n
    pe = pa * pc + (1 - pa) * (1 - pc)
    _, _, ev_f1 = m.precision_recall_f1(int(tp), int(fp), int(fn))
    return {"clips": len(files), "rows": int(n), "t2_blink_%": round(100 * b2 / n, 2), "t3_blink_%": round(100 * b3 / n, 2),
            "frame_agree_%": round(100 * po, 2), "blink_jaccard": round(both / max(either, 1), 3),
            "cohen_kappa": round((po - pe) / (1 - pe), 3), "event_f1_t3_vs_t2": round(ev_f1, 3),
            "events_t2": int(tp + fn), "events_t3": int(tp + fp),
            f"both_confident_%_(>= {conf} or <= {1 - conf:.1f})": round(100 * sure / n, 2)}


# ------------------------------------------------------------------ main
def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mpeblink", type=Path, required=True)
    ap.add_argument("--rldd", type=Path, default=ROOT / "ml" / "data" / "processed" / "rldd_v2")
    ap.add_argument("--t2", type=Path, required=True)
    ap.add_argument("--t3", type=Path, required=True)
    ap.add_argument("--commit", default="uncommitted")
    ap.add_argument("--max-clips", type=int, default=None, help="smoke runs only")
    a = ap.parse_args(argv)
    dev = t2.device()

    va = t3.load_features(a.mpeblink, "val", with_crops=True, max_clips=a.max_clips)
    y = va["blink"].astype(np.int8)
    m2 = t2.build_model(pretrained=False).to(dev)
    m2.load_state_dict(sr.load_ckpt(a.t2, dev)["state_dict"])
    c3 = sr.load_ckpt(a.t3, dev)
    m3 = t3.build_model(len(c3["features"])).to(dev)
    m3.load_state_dict(c3["state_dict"])
    mu, sd = np.asarray(c3["mu"], np.float32), np.asarray(c3["sd"], np.float32)
    p = {"teacher2": t2.predict(m2, va, dev),
         "teacher3": t3.predict(m3, t3.normalise(t3.raw_features(va), mu, sd), va, dev)}

    clips = np.asarray(va["clip"]).astype(str)
    cals, report = {}, {}
    for name, s in p.items():
        cal, held = choose(clips, s, y)
        cals[name] = cal
        report[name] = {"chosen": cal["method"], "pr_auc": round(m.average_precision(y, s), 3),
                        **{k: {kk: round(vv, 4) for kk, vv in v.items()} for k, v in held.items()}}
        print(f"\n{name} (MPEblink val {len(y):,} rows, blink {100 * y.mean():.2f} %), held-out 2-fold by clip:")
        for k, v in held.items():
            print(f"  {k:9s} log loss {v['log_loss']:.4f}  Brier {v['brier']:.4f}  ECE {v['ece']:.4f}  mean p {v['mean_p']:.4f}")
        print(f"  chosen: {cal['method']}")

    agree = rldd_agreement(a.rldd / "scores", cals["teacher2"], cals["teacher3"])
    print("\nRLDD after calibration (threshold 0.5):")
    print(agree)

    ck = ROOT / "ml" / "checkpoints"
    ck.mkdir(parents=True, exist_ok=True)
    (ck / "teacher_calibration.json").write_text(json.dumps({"fitted_on": "MPEblink val", "commit": a.commit,
                                                             "t2": str(a.t2), "t3": str(a.t3), **cals}))
    out = {"run_id": "calibration-001", "commit": a.commit, "mpeblink_val": report, "rldd_agreement": agree}
    runs = ROOT / "ml" / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    (runs / "calibration-001.json").write_text(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    main()
