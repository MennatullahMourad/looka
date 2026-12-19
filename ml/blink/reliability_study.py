"""Where do the blink and distance signals stop being trustworthy? (design of per-signal quality gates, 2026-12-14)

Development data only; this script only reads and prints, nothing is tuned automatically:
  part 1 (blink)    MPEblink val rows + the v2 scores saved by training (ml/runs/<run-id>.val_scores.npz).
                    Frozen counting-002 rule (peak 0.75 / w 1 / refractory 0 / run 2..15) for v2 and the blendshape
                    app rule (hyst 0.30 / 0.18 / 1). For every true blink: found or not (recall); for every detected
                    blink: real or not (precision); each event gets the condition of its frames (median):
                      head angle = arccos(cos pitch * cos yaw), the same angle as the app's headDeg / QualityGuard;
                      |yaw|, |pitch|; iris_px (eye size in the source video's pixels, NOT phone pixels).
                    Also: share of frames per bin (how much time a gate at that bin would drop).
  part 2 (distance) Dec 11 ruler runs (D20..D50, first 5 s skipped), uncalibrated distance per frame
                    d = focal_px * 1.17 cm / irisPx (focal recovered as in ml.distance.auto_iris_eval):
                      error by head angle, |yaw|, |pitch| bins;
                      iris stability over trailing windows of 0.5 / 1 / 2 / 3 s: (p90 - p10) / median of irisPx;
                      for each window: error of the window-median distance, and error in the most unstable quarter
                      of frames vs the rest (a useful stability gate separates the two).
  part 3 (time lost) Dec 11 reading / video / game runs: share of frames per `reason`, head angle percentiles.

Rows are bins; a bin with fewer than MIN_N events / frames prints "-" (too few to read).

Usage:
  python -m ml.blink.reliability_study --mpeblink ml/data/processed/mpeblink --scores ml/runs/student-v2-base-soft-001.val_scores.npz
  python -m ml.blink.reliability_study --skip-blink            (parts 2 and 3 only)
"""
from __future__ import annotations

import argparse
import statistics
from pathlib import Path

import numpy as np

V2_RULE = ("peak", 0.75, 1, 0, 2)
BS_RULE = ("hyst", 0.30, 0.18, 1)
ANGLE_BINS = (0, 10, 20, 30, 40, 50, 90)
MIN_N = 20
WINDOWS_S = (0.5, 1.0, 2.0, 3.0)
IRIS_CM = 1.17
SKIP_S = 5.0


# ------------------------------------------------------------------ helpers
def head_angle(pitch, yaw):
    """Angle (deg) between the face's forward axis and the camera axis for R = Rz Ry(yaw) Rx(pitch): cos = cos p cos y."""
    p, y = np.radians(np.asarray(pitch, float)), np.radians(np.asarray(yaw, float))
    return np.degrees(np.arccos(np.clip(np.cos(p) * np.cos(y), -1, 1)))


def bin_label(edges, i) -> str:
    return f"{edges[i]}-{edges[i + 1]}" if i + 1 < len(edges) - 1 else f">= {edges[i]}"


def bin_index(v: float, edges) -> int | None:
    if v is None or not np.isfinite(v):
        return None
    for i in range(len(edges) - 1):
        if edges[i] <= v < edges[i + 1] or (i == len(edges) - 2 and v >= edges[i]):
            return i
    return None


def table(title: str, rows: list[dict]) -> None:
    print(f"\n## {title}\n")
    if not rows:
        print("(nothing)")
        return
    cols = list(rows[0])
    print("| " + " | ".join(cols) + " |")
    print("|" + "---|" * len(cols))
    for r in rows:
        print("| " + " | ".join(str(r[c]) for c in cols) + " |")


def pct(a: int, b: int) -> str:
    return f"{100 * a / b:.0f}%" if b >= MIN_N else "-"


# ------------------------------------------------------------------ part 1: blink by condition
def event_outcomes(prep: dict, score: np.ndarray, rule) -> tuple[list, list]:
    """(true events [(start, stop, found)], predicted events [(start, stop, real)]) in global row coordinates."""
    from ml.blink import counting_eval as ce
    from ml.common import metrics as m

    if rule[0] == "peak":
        xs = ce.x_cache(prep, score)
        by_run = ce.peak_events_by_run(prep, xs[rule[2]], rule[1], rule[3], rule[4])
    else:
        by_run = {i: [(r[0] + s, r[0] + e) for s, e in ce.blink_events(score[r], rule)] for i, r in enumerate(prep["runs"])}
    trues, preds = [], []
    for i in range(len(prep["runs"])):
        te, pe = prep["true_g"][i], by_run.get(i, [])
        pairs = m.match_events_overlap(te, pe) if te and pe else []
        ft, fp = {a for a, _ in pairs}, {b for _, b in pairs}
        trues += [(s, e, k in ft) for k, (s, e) in enumerate(te)]
        preds += [(s, e, k in fp) for k, (s, e) in enumerate(pe)]
    return trues, preds


def condition_table(cond: np.ndarray, edges, outcomes: dict[str, tuple[list, list]], frames_ok: np.ndarray) -> list[dict]:
    rows = []
    frame_bins = np.array([bin_index(v, edges) if np.isfinite(v) else -1 for v in cond])
    n_frames = int(frames_ok.sum())
    for i in range(len(edges) - 1):
        row = {"bin": bin_label(edges, i), "frames %": f"{100 * np.sum((frame_bins == i) & frames_ok) / max(n_frames, 1):.1f}"}
        for name, (trues, preds) in outcomes.items():
            tb = [f for s, e, f in trues if bin_index(float(np.nanmedian(cond[s:e])), edges) == i]
            pb = [r for s, e, r in preds if bin_index(float(np.nanmedian(cond[s:e])), edges) == i]
            row[f"{name} recall (n)"] = f"{pct(sum(tb), len(tb))} ({len(tb)})"
            row[f"{name} precision (n)"] = f"{pct(sum(pb), len(pb))} ({len(pb)})"
        rows.append(row)
    return rows


def part_blink(mpeblink: Path, scores_path: Path) -> None:
    from ml.blink import baselines_v2 as bv
    from ml.blink import counting_eval as ce
    from ml.blink import teacher3 as t3

    rows = t3.load_features(mpeblink, "val")
    z = np.load(scores_path)
    key = lambda c, p, f: list(zip(np.asarray(c).astype(str).tolist(), np.asarray(p).astype(int).tolist(), np.asarray(f).astype(int).tolist()))
    pos = {k: i for i, k in enumerate(key(z["clip"], z["person"], z["frame"]))}
    idx = [pos.get(k) for k in key(rows["clip"], rows["person"], rows["frame"])]
    missing = sum(i is None for i in idx)
    if missing:
        raise SystemExit(f"{missing} of {len(idx)} val rows have no saved v2 score: wrong --scores file?")
    v2 = np.asarray(z["score"], float)[idx]
    bs = bv.score_blendshape(rows)
    prep = ce.prepare(rows)
    outcomes = {"v2": event_outcomes(prep, v2, V2_RULE), "blendshape": event_outcomes(prep, bs, BS_RULE)}
    pitch, yaw = np.asarray(rows["pitch"], float), np.asarray(rows["yaw"], float)
    iris = np.asarray(rows["iris_px"], float)
    ok = np.isfinite(pitch) & np.isfinite(yaw)
    print(f"MPEblink val: {len(v2)} rows, {sum(len(t) for t in prep['true'])} true blinks; frozen rules v2 {V2_RULE}, blendshape {BS_RULE}")

    table("Blink by HEAD ANGLE (deg; same angle as the app's headDeg)", condition_table(head_angle(pitch, yaw), ANGLE_BINS, outcomes, ok))
    table("Blink by |YAW| (deg; head turned left / right)", condition_table(np.abs(yaw), ANGLE_BINS, outcomes, ok))
    table("Blink by |PITCH| (deg; head up / down; sign not checked)", condition_table(np.abs(pitch), ANGLE_BINS, outcomes, ok))
    q = np.nanpercentile(iris, [0, 20, 40, 60, 80, 100])
    edges = [int(np.floor(q[0]))] + [int(round(v)) for v in q[1:-1]] + [int(np.ceil(q[-1])) + 1]
    table("Blink by EYE SIZE (iris_px in the MPEblink video, quintiles; phone pixels differ)",
          condition_table(iris, edges, outcomes, np.isfinite(iris)))


# ------------------------------------------------------------------ part 2 + 3: Dec 11 phone log
def load_session(session: Path):
    from ml.blink.a36_eval import read_csv
    from ml.blink.session_eval_20261211 import read_runs, with_wall

    logs = session / "phone_logs" / "signal_log"
    ff, sf = sorted(logs.glob("frames_*.csv")), sorted(logs.glob("seconds_*.csv"))
    taps = session / "taps_clean.csv"
    if not (ff and sf and taps.exists()):
        raise SystemExit(f"data missing under {session}")
    frames = with_wall([r for p in ff for r in read_csv(p)], [r for p in sf for r in read_csv(p)])
    seconds = [{**r, "wall": int(r["wallMs"]) / 1000} for p in sf for r in read_csv(p)]
    return frames, seconds, read_runs(read_csv(taps))


def _f(r: dict, k: str) -> float:
    v = r.get(k, "")
    return float(v) if v not in ("", None) else float("nan")


def stability(times: list[float], iris: list[float], w: float) -> list[float]:
    """(p90 - p10) / median of irisPx over the trailing w seconds (current frame included); NaN with < 3 frames."""
    out, a = [], 0
    for i, t in enumerate(times):
        while times[a] < t - w:
            a += 1
        win = iris[a:i + 1]
        if len(win) < 3:
            out.append(float("nan"))
            continue
        s = sorted(win)
        out.append((s[int(0.9 * (len(s) - 1))] - s[int(0.1 * (len(s) - 1))]) / statistics.median(s))
    return out


def window_distance(times: list[float], iris: list[float], w: float, focal: float) -> list[float]:
    out, a = [], 0
    for i, t in enumerate(times):
        while times[a] < t - w:
            a += 1
        out.append(focal * IRIS_CM / statistics.median(iris[a:i + 1]))
    return out


def part_distance(frames, seconds, runs) -> None:
    from ml.distance.auto_iris_eval import recover_focal_px
    from ml.blink.session_eval_20261211 import inside

    est = sorted(recover_focal_px(frames, seconds))
    if not est:
        print("\n(distance: no second with both a logged distance and an iris size; skipped)")
        return
    focal = statistics.median(est)
    print(f"\nfocal_px = {focal:.1f} (recovered from the log, assumes no ruler calibration, as auto_iris_eval)")
    pts = []  # (true, person, wall, irisPx, angle, |yaw|, |pitch|)
    for p, r in runs:
        if not (r.name.startswith("D") and r.name[1:].isdigit()):
            continue
        true = int(r.name[1:])
        for x in inside(frames, r.start + SKIP_S, r.stop):
            ip = _f(x, "irisPx")
            if x.get("face") == "1" and np.isfinite(ip) and ip > 0:
                pts.append((true, p, x["wall"], ip, _f(x, "headDeg"), abs(_f(x, "yawDeg")), abs(_f(x, "pitchDeg"))))
    if len(pts) < MIN_N:
        print("(distance: too few ruler frames)")
        return
    err = [focal * IRIS_CM / ip - t for t, _, _, ip, *_ in pts]
    print(f"ruler frames with a face: {len(pts)} | uncalibrated MAE {statistics.mean(map(abs, err)):.1f} cm, bias {statistics.mean(err):+.1f} cm")

    for title, col in (("head angle (headDeg)", 4), ("|yaw|", 5), ("|pitch|", 6)):
        rows = []
        for i in range(len(ANGLE_BINS) - 1):
            e = [err[k] for k, q in enumerate(pts) if bin_index(q[col], ANGLE_BINS) == i]
            rows.append({"bin": bin_label(ANGLE_BINS, i), "frames": len(e),
                         "MAE cm": f"{statistics.mean(map(abs, e)):.1f}" if len(e) >= MIN_N else "-",
                         "bias cm": f"{statistics.mean(e):+.1f}" if len(e) >= MIN_N else "-"})
        table(f"Distance error by {title} (uncalibrated, per frame)", rows)

    rows = []
    for w in WINDOWS_S:
        errs, stab = [], []
        for key in sorted({(q[0], q[1]) for q in pts}):
            seg = sorted((q for q in pts if (q[0], q[1]) == key), key=lambda q: q[2])
            t, ip = [q[2] for q in seg], [q[3] for q in seg]
            d = window_distance(t, ip, w, focal)
            errs += [abs(x - key[0]) for x in d]
            stab += stability(t, ip, w)
        good = [(s, e) for s, e in zip(stab, errs) if np.isfinite(s)]
        if len(good) < 4 * MIN_N:
            continue
        cut = sorted(s for s, _ in good)[int(0.75 * (len(good) - 1))]
        hi = [e for s, e in good if s > cut]
        lo = [e for s, e in good if s <= cut]
        rows.append({"window s": w, "MAE of window-median distance cm": f"{statistics.mean(errs):.2f}",
                     "stability p75": f"{cut:.3f}", "MAE most unstable 25 % cm": f"{statistics.mean(hi):.2f}" if hi else "-",
                     "MAE other 75 % cm": f"{statistics.mean(lo):.2f}", "gap cm": f"{statistics.mean(hi) - statistics.mean(lo):+.2f}" if hi else "-"})
    table("Iris stability windows (bigger gap = the stability score separates bad frames better)", rows)


def part_time_lost(frames, runs) -> None:
    from collections import Counter

    from ml.blink.session_eval_20261211 import inside

    rows = []
    for p, r in runs:
        if r.name not in ("R1", "R2", "R3"):
            continue
        f = inside(frames, r.start, r.stop)
        if not f:
            continue
        reasons = Counter(x["reason"] or "ok" for x in f)
        ang = sorted(v for v in (_f(x, "headDeg") for x in f if x.get("face") == "1") if np.isfinite(v))
        q = lambda k: f"{ang[int(k * (len(ang) - 1))]:.0f}" if ang else "-"
        rows.append({"person": p, "run": r.name, "frames": len(f),
                     **{k: f"{100 * reasons.get(k, 0) / len(f):.0f}%" for k in ("ok", "head_angle", "no_face", "dark")},
                     "headDeg p50 / p75 / p90": f"{q(0.5)} / {q(0.75)} / {q(0.9)}"})
    table("Dec 11 reading / video / game runs: share of frames per reason (app rules at the time) and head angle", rows)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--mpeblink", type=Path, default=Path("ml/data/processed/mpeblink"))
    ap.add_argument("--scores", type=Path, default=Path("ml/runs/student-v2-base-soft-001.val_scores.npz"))
    ap.add_argument("--session", type=Path, default=Path("ml/data/raw/session_2026-12-11"))
    ap.add_argument("--skip-blink", action="store_true")
    ap.add_argument("--skip-session", action="store_true")
    a = ap.parse_args(argv)
    if not a.skip_blink:
        part_blink(a.mpeblink, a.scores)
    if not a.skip_session:
        frames, seconds, runs = load_session(a.session)
        part_distance(frames, seconds, runs)
        part_time_lost(frames, runs)


if __name__ == "__main__":
    main()
