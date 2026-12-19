"""A36 blink evaluation: the phone's blink counts against an observer's taps (T1 ground truth).

Inputs (never in git; they live under ml/data/raw/):
  * frames_YYYYMMDD.csv / seconds_YYYYMMDD.csv   the T0 signal log pulled from the phone
  * taps.csv                                     the «عدّاد الرمش» page (ml/tools/blink_tap.html):
                                                 run,startMs,kind,tapMs,tapTime  (kind = blink | mark | stop)

Clocks
  * frames carry tMs = ms since the eye service started (elapsedRealtime). seconds rows carry both wallMs and
    tMs, so wall = tMs + median(wallMs - tMs) inside the same service run. A service restart makes tMs start
    again from 0: the files are cut into "segments" where tMs goes back, and segments are paired in order.
  * the observer's phone clock and the A36 clock are both network time, but may differ by up to ~1 s, and the
    observer taps 0.2-0.4 s late. So one extra shift per run is searched (-2..+2 s, 50 ms steps) that matches
    the most blinks; it is reported, so a strange shift is visible.

Matching: a phone blink and a tap match when they are within TOL_S seconds (one-to-one, greedy by time).
Reported per run and per detector column (blink = the app's counter, shadowBlink = the other detector):
  phone blinks, taps, matched, precision, recall, F1, the shift, and the per-minute blink-count MAE
  (blinks/min, minutes fully inside the run). Taps are not perfect truth: an observer misses fast blinks, so
  "precision" is a lower bound (some phone "false" blinks are real blinks the observer missed).

Also reported: `t1` = the T1 rules (ml/blink/t1_rules.py) re-run on the logged BLENDSHAPE scores (blinkL / blinkR),
and `t1_cnn` = the same rules on the logged cnnScore (parameters t1_rules.T1_CNN, fixed in advance). cnnScore is
the model the debug switch had on (k9, or k5 in a k5 run), so a k5 run's t1_cnn is T1 on k5.

Usage
  python -m ml.blink.a36_eval --log ml/data/raw/a36_t0/2026-11-30 --taps ml/data/raw/a36_t1/2026-11-30/taps.csv
"""
from __future__ import annotations

import argparse
import csv
import statistics
from dataclasses import dataclass
from pathlib import Path

# k9_rule2 (a36-003c): the k9 counting rule frozen from rate15-k9-rule (MPEblink val), replayed on the logged cnnScore
# with NO tuning on A36 data. (close, open, min_run, max_run). Frozen 2026-12-04: rate15-k9-rule final_rule on all
# MPEblink val tracks (folds did not agree: 0.45/0.40/3 and 0.35/0.30/3).
K9_RULE2: tuple[float, float, int, int] | None = (0.40, 0.30, 3, 15)
K9_RULE2_SKIP = ("k5",)  # runs whose name contains this used the k5 model: no k9_rule2 row

TOL_S = 0.6
SHIFT_RANGE_S = 2.0
SHIFT_STEP_S = 0.05
DETECTORS = ("blink", "shadowBlink", "t1", "t1_cnn")


# ------------------------------------------------------------------ reading
def read_csv(path: Path) -> list[dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def segments(rows: list[dict[str, str]]) -> list[list[dict[str, str]]]:
    """Cut rows where tMs goes back (the service restarted)."""
    out: list[list[dict[str, str]]] = []
    last = None
    for r in rows:
        t = int(r["tMs"])
        if last is None or t < last:
            out.append([])
        out[-1].append(r)
        last = t
    return out


def phone_blinks(frame_rows: list[dict[str, str]], second_rows: list[dict[str, str]], column: str = "blink") -> list[float]:
    """Wall-clock times (s) of the frames where `column` == 1."""
    fsegs, ssegs = segments(frame_rows), segments(second_rows)
    if len(fsegs) != len(ssegs):
        raise ValueError(f"{len(fsegs)} frame segments but {len(ssegs)} second segments: the files do not belong together")
    out: list[float] = []
    for fs, ss in zip(fsegs, ssegs):
        offset = statistics.median(int(r["wallMs"]) - int(r["tMs"]) for r in ss)
        out += [(int(r["tMs"]) + offset) / 1000 for r in fs if r.get(column) == "1"]
    return sorted(out)


def phone_rule_column(frames: list[dict[str, str]], rule: tuple[float, float, int, int], name: str) -> list[dict[str, str]]:
    """Replays CnnBlinkDetector's counting (hysteresis + closed-run length) on the logged cnnScore: closed when
    score >= close, open again when score < open; a blink = a closed run of min_run..max_run scores, marked on the
    first open score. A row without a score (no face / window not full / CNN off) or a service restart ends the run
    without a blink, like the detector's reset()."""
    close, open_, min_run, max_run = rule
    out = []
    run = 0
    last_t = None
    for r in frames:
        t = int(r["tMs"])
        hit = False
        s = r.get("cnnScore", "")
        if (last_t is not None and t < last_t) or s == "" or r.get("face") != "1":
            run = 0
        else:
            v = float(s)
            if run == 0:
                run = 1 if v >= close else 0
            elif v >= open_:
                run += 1
            else:
                hit = min_run <= run <= max_run
                run = 0
        last_t = t
        out.append({**r, name: "1" if hit else "0"})
    return out


@dataclass
class Run:
    name: str
    start: float  # s, wall clock
    stop: float | None
    taps: list[float]
    marks: list[float]


def read_taps(rows: list[dict[str, str]]) -> list[Run]:
    runs: dict[tuple[str, str], Run] = {}
    for r in rows:
        key = (r["run"], r["startMs"])
        run = runs.setdefault(key, Run(r["run"], int(r["startMs"]) / 1000, None, [], []))
        if r["kind"] == "blink":
            run.taps.append(int(r["tapMs"]) / 1000)
        elif r["kind"] == "mark":
            run.marks.append(int(r["tapMs"]) / 1000)
        elif r["kind"] == "stop" and r["tapMs"]:
            run.stop = int(r["tapMs"]) / 1000
    for run in runs.values():
        run.taps.sort()
        if run.stop is None:
            run.stop = max([run.start, *run.taps, *run.marks])
    return sorted(runs.values(), key=lambda x: x.start)


# ------------------------------------------------------------------ matching
def match(phone: list[float], taps: list[float], tol: float = TOL_S) -> int:
    """Greedy one-to-one matches within `tol` seconds (both lists sorted)."""
    return _match(phone, taps, tol)[0]


def _match(phone: list[float], taps: list[float], tol: float = TOL_S) -> tuple[int, float]:
    """(matches, sum of |phone - tap| over the matches)"""
    i = j = n = 0
    err = 0.0
    while i < len(phone) and j < len(taps):
        d = phone[i] - taps[j]
        if abs(d) <= tol:
            n += 1
            err += abs(d)
            i += 1
            j += 1
        elif d < 0:
            i += 1
        else:
            j += 1
    return n, err


def best_shift(phone: list[float], taps: list[float]) -> float:
    """The shift (s) added to the taps that matches the most blinks; among those, the one with the smallest
    total time difference (the observer's delay), then the smallest |shift|."""
    steps = int(round(SHIFT_RANGE_S / SHIFT_STEP_S))
    best: tuple[int, float, float] | None = None  # (-matches, error, |shift|)
    shift = 0.0
    for k in range(-steps, steps + 1):
        s = k * SHIFT_STEP_S
        n, err = _match(phone, [t + s for t in taps])
        key = (-n, round(err, 6), abs(s))
        if best is None or key < best:
            best, shift = key, s
    return round(shift, 3)


def per_minute_mae(phone: list[float], taps: list[float], start: float, stop: float) -> float | None:
    """Mean |phone - taps| blinks per full minute inside [start, stop)."""
    mins = int((stop - start) // 60)
    if mins < 1:
        return None
    diffs = []
    for m in range(mins):
        a, b = start + 60 * m, start + 60 * (m + 1)
        diffs.append(abs(sum(a <= t < b for t in phone) - sum(a <= t < b for t in taps)))
    return sum(diffs) / len(diffs)


def evaluate(run: Run, phone_all: list[float]) -> dict[str, object]:
    assert run.stop is not None
    phone = [t for t in phone_all if run.start - SHIFT_RANGE_S <= t <= run.stop + SHIFT_RANGE_S]
    shift = best_shift(phone, run.taps)
    taps = [t + shift for t in run.taps]
    phone_in = [t for t in phone if run.start <= t <= run.stop]
    n = match(phone_in, taps)
    p = n / len(phone_in) if phone_in else 0.0
    r = n / len(taps) if taps else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    minutes = (run.stop - run.start) / 60
    return {
        "run": run.name,
        "minutes": round(minutes, 1),
        "taps": len(taps),
        "phone": len(phone_in),
        "matched": n,
        "precision_lb": round(p, 3),
        "recall": round(r, 3),
        "f1": round(f1, 3),
        "shift_s": shift,
        "taps_per_min": round(len(taps) / minutes, 1) if minutes else None,
        "phone_per_min": round(len(phone_in) / minutes, 1) if minutes else None,
        "mae_per_min": per_minute_mae(phone_in, taps, run.start, run.stop),
    }


# ------------------------------------------------------------------ CLI
def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--log", type=Path, required=True, help="folder with frames_*.csv and seconds_*.csv")
    ap.add_argument("--taps", type=Path, required=True, help="taps.csv from the blink counter page")
    a = ap.parse_args(argv)
    frames: list[dict[str, str]] = []
    seconds: list[dict[str, str]] = []
    for f in sorted(a.log.glob("frames_*.csv")):
        frames += read_csv(f)
    for f in sorted(a.log.glob("seconds_*.csv")):
        seconds += read_csv(f)
    from ml.blink import t1_rules

    frames = t1_rules.as_column(frames)
    frames = t1_rules.as_column(frames, t1_rules.T1_CNN, name="t1_cnn", cnn=True)
    detectors = list(DETECTORS)
    if K9_RULE2 is not None:
        frames = phone_rule_column(frames, K9_RULE2, "k9_rule2")
        detectors.append("k9_rule2")
    runs = read_taps(read_csv(a.taps))
    cols = ["run", "minutes", "taps", "phone", "matched", "precision_lb", "recall", "f1", "shift_s", "taps_per_min", "phone_per_min", "mae_per_min"]
    for det in detectors:
        phone = phone_blinks(frames, seconds, det)
        title = f" (rule {K9_RULE2}, k9 runs only)" if det == "k9_rule2" else ""
        print(f"\n## detector column: {det}{title}\n")
        print("| " + " | ".join(cols) + " |")
        print("|" + "---|" * len(cols))
        for run in runs:
            if det == "k9_rule2" and any(s in run.name.lower() for s in K9_RULE2_SKIP):
                continue
            res = evaluate(run, phone)
            print("| " + " | ".join("" if res[c] is None else str(res[c]) for c in cols) + " |")


if __name__ == "__main__":
    main()
