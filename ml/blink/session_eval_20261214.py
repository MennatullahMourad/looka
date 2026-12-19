"""Session 2026-12-14 (Samsung A36, development, Dec 11 people): condition (b) of the Dec 15 main-detector rule.

Rule (PROJECT.md, Decisions 2026-12-13, fixed before any Dec 14 number):
  (b) against the observer's taps, pooled over people and activities, SAME frames for both methods:
      event F1(v2) >= F1(blendshape app rule) - 0.05  AND  rate MAE(v2) <= MAE(blendshape) + 1.0 blinks/min;
      ties go to v2.
  (b) is NOT used if there are < 150 tapped blinks, < 3 people, or the log has no v2Score (with the frame it scores).
  No retuning on Dec 14 data: both methods are recounted here with frozen rules.

Inputs (never in git): ml/data/raw/session_2026-12-14/
  phone_logs/signal_log/frames_*.csv, seconds_*.csv   the A36 debug-build log
  taps_clean.csv                                      run,startMs,kind,tapMs,tapTime,person (as Dec 11)

frames_*.csv columns used: tMs, face, blinkL, blinkR, k9Score, v2Score, v2ForTMs.
  v2Score sits on the row of the frame it scores (rows are written 2 frames late for that); v2ForTMs must equal the
  row's tMs, checked here. The app's own blink / shadowBlink columns are NOT used: every method is recounted in Python
  so the decision does not depend on the Kotlin counter.

Methods, recounted on the same frames (rows with face = 1 and v2Score, blinkL, blinkR all present):
  v2         counting-002 rule: peak, threshold 0.75, smoothing 1, refractory 0, run 2..15 frames, baseline = running
             median of the last 900 frames of the same service run (kept across face-loss gaps, as on the phone;
             a service restart, where tMs goes back, starts a new history).
  blendshape app rule hyst 0.30 / 0.18 / 1 on mean(blinkL, blinkR).
  k9         app rule hyst 0.45 / 0.36 / 2 on k9Score (shadow; reported, not part of the decision).
  A run (for smoothing / hysteresis) = consecutive common frames inside one service run; any other row ends it.
  Blink time = wall-clock time of the event's first frame (the same anchor for every method).

Matching and clock sync as Dec 11 (ml/blink/session_eval_20261211.py): wall time per service run from the seconds
rows; a tap matches a blink when tap - blink is in [-0.2, +0.8] s, one-to-one; one extra tap shift per run and per
method searched in -3..+3 s (0.1 s steps), most matches then smallest |shift|. A rotated-taps "chance" F1 is
printed next to it. Pooled: TP / FP / FN summed over runs -> F1; rate MAE = mean |phone - taps| blinks per full
minute inside each run, over all full minutes of all runs. Paired bootstrap over runs (1000) for v2 - blendshape:
report only, the decision uses the point estimates as recorded.

PLAN CHANGE (Menna, 2026-12-13 22:11): one session only, Dec 16 = the final evaluation; main is fixed before it by
(a) + (c), so the "(b)" verdict line is ignored there and only the numbers are used.

Two observers (Menna, 2026-12-13): if <session>/taps_observer2.csv exists (same format, same run names and person),
everything is also scored against observer 2, and observer 2's taps are matched to observer 1's (|difference| <= 0.5 s,
one clock shift per run, only while both were counting): the pooled human-vs-human F1 is the ceiling to compare the
detectors with, since the taps themselves miss blinks.

Usage:
  python -m ml.blink.session_eval_20261214 --session ml/data/raw/session_2026-12-16 --out ml/runs/session-20261216-final.json
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
from pathlib import Path

import numpy as np

from ml.blink import counting_eval as ce
from ml.blink.a36_eval import read_csv, segments
from ml.blink.session_eval_20261211 import best_shift, chance_f1, f1, matches, read_runs, table, with_wall

V2_RULE = ("peak", 0.75, 1, 0, 2)  # counting-002 final rule (blink_v2.json counting_rule)
APP = ce.APP_RULES  # blendshape ("hyst", 0.30, 0.18, 1), k9 ("hyst", 0.45, 0.36, 2)
F1_MARGIN, MAE_MARGIN = 0.05, 1.0
MIN_TAPS, MIN_PEOPLE = 150, 3
NEEDED = ("tMs", "face", "blinkL", "blinkR", "v2Score", "v2ForTMs")
EPS = 1e-9


# ------------------------------------------------------------------ frames -> events
def _num(v: str | None) -> float:
    return float(v) if v not in (None, "") else float("nan")


def log_problems(frames: list[dict]) -> list[str]:
    """Reasons the log cannot be used for (b): missing columns, no v2 scores, v2ForTMs not equal to tMs."""
    if not frames:
        return ["no frames in the log"]
    missing = [c for c in NEEDED if c not in frames[0]]
    if missing:
        return [f"missing columns: {', '.join(missing)}"]
    scored = [r for r in frames if r["v2Score"] != ""]
    out = []
    if not scored:
        out.append("v2Score is empty on every row")
    bad = sum(r["v2ForTMs"] != r["tMs"] for r in scored)
    if bad:
        out.append(f"v2ForTMs differs from tMs on {bad} of {len(scored)} scored rows")
    return out


def common_mask(frames: list[dict]) -> np.ndarray:
    return np.array([r["face"] == "1" and r["v2Score"] != "" and r["blinkL"] != "" and r["blinkR"] != "" for r in frames])


def runs_and_tracks(frames: list[dict], ok: np.ndarray) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Runs = consecutive ok rows inside one service segment; tracks = all ok rows of one segment (baseline history).
    Indices are into the ok rows only."""
    seg = np.zeros(len(frames), np.int64)
    k, last = -1, None
    for i, r in enumerate(frames):
        t = int(r["tMs"])
        if last is None or t < last:
            k += 1
        seg[i], last = k, t
    pos = np.cumsum(ok) - 1
    runs, tracks = [], []
    for s in np.unique(seg[ok]):
        rows = np.flatnonzero(ok & (seg == s))
        tracks.append(pos[rows])
        cut = np.flatnonzero(np.diff(rows) > 1) + 1
        runs += [pos[part] for part in np.split(rows, cut)]
    return runs, tracks


def events(score: np.ndarray, rule, runs, tracks) -> list[int]:
    """First frame (index into the ok rows) of every counted blink."""
    xs = {rule[2]: ce.baseline_x(score, runs, rule[2], tracks)} if rule[0] == "peak" else None
    starts = []
    for r in runs:
        x_by_w = {w: x[r] for w, x in xs.items()} if xs else None
        starts += [int(r[s]) for s, _ in ce.blink_events(score[r], rule, x_by_w)]
    return sorted(starts)


def method_blinks(frames: list[dict]) -> dict[str, list[float]]:
    """Wall times (s) of the blinks of every method, recounted on the common frames. frames need `wall`."""
    ok = common_mask(frames)
    rows = [r for r, o in zip(frames, ok) if o]
    wall = np.array([r["wall"] for r in rows])
    runs, tracks = runs_and_tracks(frames, ok)
    out = {}
    v2 = np.array([_num(r["v2Score"]) for r in rows])
    out["v2"] = wall[events(v2, V2_RULE, runs, tracks)].tolist()
    bs = np.array([(_num(r["blinkL"]) + _num(r["blinkR"])) / 2 for r in rows])
    out["blendshape"] = wall[events(bs, APP["blendshape"], runs, tracks)].tolist()
    if rows and "k9Score" in rows[0]:
        k9_ok = ok & np.array([r.get("k9Score", "") != "" for r in frames])
        k_rows = [r for r, o in zip(frames, k9_ok) if o]
        if k_rows:
            k_runs, k_tracks = runs_and_tracks(frames, k9_ok)
            k9 = np.array([_num(r["k9Score"]) for r in k_rows])
            kw = np.array([r["wall"] for r in k_rows])
            out["k9 (shadow)"] = kw[events(k9, APP["k9"], k_runs, k_tracks)].tolist()
    return out


# ------------------------------------------------------------------ per run / pooled
def minute_diffs(phone: list[float], taps: list[float], start: float, stop: float) -> list[int]:
    mins = int((stop - start) // 60)
    return [abs(sum(start + 60 * k <= t < start + 60 * (k + 1) for t in phone)
                - sum(start + 60 * k <= t < start + 60 * (k + 1) for t in taps)) for k in range(mins)]


def run_stats(run, blinks: list[float]) -> dict:
    phone = [t for t in blinks if run.start <= t <= run.stop]
    shift, n = best_shift(phone, run.taps)
    return {"tp": n, "fp": len(phone) - n, "fn": len(run.taps) - n, "shift": shift,
            "tp_shift0": matches(phone, run.taps), "phone": len(phone),
            "diffs": minute_diffs(phone, [t + shift for t in run.taps], run.start, run.stop)}


def pooled(stats: list[dict]) -> dict:
    tp, fp, fn = (sum(s[k] for s in stats) for k in ("tp", "fp", "fn"))
    diffs = [d for s in stats for d in s["diffs"]]
    t0 = sum(s["tp_shift0"] for s in stats)
    return {"tp": tp, "fp": fp, "fn": fn,
            "recall": tp / (tp + fn) if tp + fn else float("nan"),
            "precision": tp / (tp + fp) if tp + fp else float("nan"),
            "event_f1": f1(tp, tp + fp, tp + fn),
            "event_f1_shift0": f1(t0, tp + fp, tp + fn),
            "rate_mae": statistics.mean(diffs) if diffs else float("nan"), "minutes": len(diffs)}


def decide(v2: dict, bs: dict) -> dict:
    f1_ok = v2["event_f1"] >= bs["event_f1"] - F1_MARGIN - EPS
    mae_ok = np.isfinite(v2["rate_mae"]) and np.isfinite(bs["rate_mae"]) and v2["rate_mae"] <= bs["rate_mae"] + MAE_MARGIN + EPS
    return {"f1_ok": bool(f1_ok), "mae_ok": bool(mae_ok), "b_passed": bool(f1_ok and mae_ok)}


def bootstrap(per_run: dict[str, list[dict]], n: int = 1000, seed: int = 0) -> dict:
    """Paired over runs: v2 - blendshape for pooled F1 and rate MAE. Report only."""
    rng = np.random.default_rng(seed)
    k = len(per_run["v2"])
    df1, dmae = [], []
    for _ in range(n):
        idx = rng.integers(0, k, k)
        a, b = pooled([per_run["v2"][i] for i in idx]), pooled([per_run["blendshape"][i] for i in idx])
        df1.append(a["event_f1"] - b["event_f1"])
        if np.isfinite(a["rate_mae"]) and np.isfinite(b["rate_mae"]):
            dmae.append(a["rate_mae"] - b["rate_mae"])
    return {"f1_diff_ci": ce.ci(np.array(df1)), "mae_diff_ci": ce.ci(np.array(dmae))}


def evaluate(frames: list[dict], seconds: list[dict], runs_with_people: list, run_filter: str | None = None) -> dict:
    """runs_with_people: [(person, Run)] from session_eval_20261211.read_runs."""
    chosen = [(p, r) for p, r in runs_with_people
              if r.taps and (run_filter is None or re.search(run_filter, r.name))]
    n_taps = sum(len(r.taps) for _, r in chosen)
    people = sorted({p for p, _ in chosen})
    out = {"runs": [f"{p}/{r.name}" for p, r in chosen], "tapped_blinks": n_taps, "people": people,
           "rules": {"v2": list(V2_RULE), "blendshape": list(APP["blendshape"]), "k9": list(APP["k9"])}}
    reasons = log_problems(frames)
    if n_taps < MIN_TAPS:
        reasons.append(f"only {n_taps} tapped blinks (< {MIN_TAPS})")
    if len(people) < MIN_PEOPLE:
        reasons.append(f"only {len(people)} people (< {MIN_PEOPLE})")
    if any(r.startswith("missing columns") or r == "no frames in the log" for r in reasons):
        out.update(b_used=False, reasons=reasons)
        return out
    wf = with_wall(frames, seconds)
    blinks = method_blinks(wf)
    ok = common_mask(wf)
    per_run = {m: [run_stats(r, b) for _, r in chosen] for m, b in blinks.items()}
    out["pooled"] = {m: pooled(s) for m, s in per_run.items()}
    out["per_run"] = []
    for i, (p, r) in enumerate(chosen):
        inside = [o for x, o in zip(wf, ok) if r.start <= x["wall"] <= r.stop]
        row = {"person": p, "run": r.name, "min": round((r.stop - r.start) / 60, 2), "taps": len(r.taps),
               "common frames %": round(100 * sum(inside) / len(inside), 1) if inside else None}
        for m in blinks:
            s = per_run[m][i]
            row[m] = {"phone": s["phone"], "tp": s["tp"], "f1": round(f1(s["tp"], s["phone"], len(r.taps)), 3),
                      "shift_s": s["shift"], "per_min_mae": round(statistics.mean(s["diffs"]), 2) if s["diffs"] else None}
        ch = chance_f1([t for t in blinks["v2"] if r.start <= t <= r.stop], r.taps, r.start, r.stop)
        row["v2 chance F1 med / p95"] = None if ch is None else [round(ch[0], 3), round(ch[1], 3)]
        out["per_run"].append(row)
    if len(chosen) >= 2:
        out["bootstrap_report_only"] = bootstrap(per_run)
    out["decision"] = decide(out["pooled"]["v2"], out["pooled"]["blendshape"])
    out["b_used"] = not reasons
    out["reasons"] = reasons
    return out


# ------------------------------------------------------------------ two observers
TAP_TOL_S = 0.5  # tap vs tap: symmetric, both observers tap late by a similar amount


def tap_matches(a: list[float], b: list[float], tol: float = TAP_TOL_S) -> int:
    """Greedy one-to-one matches with |a - b| <= tol (both sorted)."""
    i = j = n = 0
    while i < len(a) and j < len(b):
        d = b[j] - a[i]
        if abs(d) <= tol + 1e-9:
            n, i, j = n + 1, i + 1, j + 1
        elif d < 0:
            j += 1
        else:
            i += 1
    return n


def observer_agreement(runs1: list, runs2: list) -> dict:
    """Observer 2's taps against observer 1's on the same person and run (paired by run name + person, nearest start),
    inside the time both were counting. One clock shift per run in -3..+3 s (0.1 s), as for the phone. This is the
    human ceiling: a detector that agrees with observer 1 about as well as observer 2 does counts like a person."""
    from ml.blink.session_eval_20261211 import SHIFTS

    rows, tp = [], [0, 0, 0]
    for p, r in runs1:
        cands = [r2 for p2, r2 in runs2 if p2 == p and r2.name == r.name]
        if not r.taps or not cands:
            continue
        r2 = min(cands, key=lambda x: abs(x.start - r.start))
        a0, b0 = max(r.start, r2.start), min(r.stop, r2.stop)
        if b0 - a0 < 10:
            continue
        t1 = [t for t in r.taps if a0 <= t <= b0]
        n, _, s = max((tap_matches(t1, [t + s for t in r2.taps if a0 <= t + s <= b0]), -abs(s), s) for s in SHIFTS)
        t2 = [t for t in r2.taps if a0 <= t + s <= b0]
        rows.append({"person": p, "run": r.name, "sec": round(b0 - a0), "observer 1": len(t1), "observer 2": len(t2),
                     "matched": n, "shift_s": s, "F1": round(f1(n, len(t1), len(t2)), 3)})
        tp = [tp[0] + n, tp[1] + len(t1), tp[2] + len(t2)]
    return {"per_run": rows, "matched": tp[0], "observer1_taps": tp[1], "observer2_taps": tp[2],
            "human_f1": f1(tp[0], tp[1], tp[2]) if rows else float("nan")}


# ------------------------------------------------------------------ CLI
def fmt(x, nd=3) -> str:
    return "-" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{nd}f}"


def report(res: dict) -> None:
    if not res["b_used"]:
        print("VERDICT: (b) NOT USED -> decide with (a) + (c). Reasons: " + "; ".join(res["reasons"]))
    else:
        d = res["decision"]
        print("VERDICT: (b) " + ("PASSED (v2 can be main if (c) also passes)" if d["b_passed"] else "FAILED -> main = blendshape, v2 shadow")
              + f" | F1 condition {'ok' if d['f1_ok'] else 'NOT ok'}, MAE condition {'ok' if d['mae_ok'] else 'NOT ok'}")
    print(f"tapped blinks {res['tapped_blinks']} | people {len(res['people'])} {res['people']} | runs {len(res['runs'])}")
    if "pooled" not in res:
        return
    rows = []
    for m, p in res["pooled"].items():
        rows.append({"method": m, "recall": fmt(p["recall"]), "precision": fmt(p["precision"]), "event F1": fmt(p["event_f1"]),
                     "F1 shift 0": fmt(p["event_f1_shift0"]), "rate MAE /min": fmt(p["rate_mae"], 2),
                     "full minutes": p["minutes"], "TP / FP / FN": f"{p['tp']} / {p['fp']} / {p['fn']}"})
    table("Pooled over people and activities (same frames)", rows)
    v2, bs = res["pooled"]["v2"], res["pooled"]["blendshape"]
    print(f"\nF1:  v2 {fmt(v2['event_f1'])} >= blendshape {fmt(bs['event_f1'])} - {F1_MARGIN} = {fmt(bs['event_f1'] - F1_MARGIN)} ?"
          f"  {res['decision']['f1_ok']}")
    print(f"MAE: v2 {fmt(v2['rate_mae'], 2)} <= blendshape {fmt(bs['rate_mae'], 2)} + {MAE_MARGIN} = {fmt(bs['rate_mae'] + MAE_MARGIN, 2)} ?"
          f"  {res['decision']['mae_ok']}")
    if "bootstrap_report_only" in res:
        b = res["bootstrap_report_only"]
        print(f"bootstrap over runs (report only): F1 v2-bs [{fmt(b['f1_diff_ci'][0])}, {fmt(b['f1_diff_ci'][1])}],"
              f" MAE v2-bs [{fmt(b['mae_diff_ci'][0], 2)}, {fmt(b['mae_diff_ci'][1], 2)}]")
    flat = []
    for r in res["per_run"]:
        row = {k: r[k] for k in ("person", "run", "min", "taps", "common frames %")}
        for m in res["pooled"]:
            s = r[m]
            row[m] = f"{s['phone']} / F1 {s['f1']} / shift {s['shift_s']:+.1f} / MAE {fmt(s['per_min_mae'], 1)}"
        row["v2 chance F1 med / p95"] = r["v2 chance F1 med / p95"]
        flat.append(row)
    table("Per run (phone blinks / F1 / tap shift / per-minute MAE)", flat)


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--session", type=Path, default=Path("ml/data/raw/session_2026-12-14"))
    ap.add_argument("--taps", type=Path, default=None, help="default: <session>/taps_clean.csv")
    ap.add_argument("--taps2", type=Path, default=None,
                    help="second observer's taps (same format, same run names + person); default: <session>/taps_observer2.csv if it exists")
    ap.add_argument("--runs", default=None, help="regex on run names; default: every run with blink taps")
    ap.add_argument("--out", type=Path, default=None, help="write the results as JSON")
    a = ap.parse_args(argv)
    logs = a.session / "phone_logs" / "signal_log"
    frames = [r for p in sorted(logs.glob("frames_*.csv")) for r in read_csv(p)]
    seconds = [r for p in sorted(logs.glob("seconds_*.csv")) for r in read_csv(p)]
    runs = read_runs(read_csv(a.taps or a.session / "taps_clean.csv"))
    print(f"frames {len(frames)} | seconds {len(seconds)} | service runs {len(segments(frames))}")
    res = evaluate(frames, seconds, runs, a.runs)
    report(res)
    taps2 = a.taps2 or (a.session / "taps_observer2.csv")
    if taps2.exists():
        runs2 = read_runs(read_csv(taps2))
        print("\n\n# Observer 2 as the reference (same frames, same rules)\n")
        res["observer2"] = evaluate(frames, seconds, runs2, a.runs)
        report(res["observer2"])
        agree = observer_agreement([(p, r) for p, r in runs if a.runs is None or re.search(a.runs, r.name)], runs2)
        res["human_agreement"] = agree
        table(f"Human vs human (observer 2 vs observer 1, |difference| <= {TAP_TOL_S} s, one shift per run)", agree["per_run"])
        print(f"\nhuman F1 (pooled) = {fmt(agree['human_f1'])}  | v2 vs observer 1 = {fmt(res.get('pooled', {}).get('v2', {}).get('event_f1'))}"
              f"  | v2 vs observer 2 = {fmt(res['observer2'].get('pooled', {}).get('v2', {}).get('event_f1'))}")
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
        print(f"\nwrote {a.out}")
    return res


if __name__ == "__main__":
    main()
