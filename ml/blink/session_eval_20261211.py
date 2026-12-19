"""Session 2026-12-11 (Samsung A73): blink, look-down, left-eye and distance checks for 4 people.

Inputs (never in git): ml/data/raw/session_2026-12-11/
  phone_logs/signal_log/frames_*.csv, seconds_*.csv     the T0 signal log
  taps_clean.csv                                        run,startMs,kind,tapMs,tapTime,person
Reading, segmenting and the per-minute error are reused from ml/blink/a36_eval.py.

Time mapping: each service run (segment, cut where tMs goes back) gets its own wallMs - tMs offset from its own
seconds rows.
Matching: a tap matches a phone blink when tap - phone is in [-0.2, +0.8] s (the observer taps late). One extra
tap shift per run is searched in -3..+3 s (0.1 s steps) for the most matches. Because that search inflates the
score, the same search is repeated with the taps rotated inside the run ("chance"): a real match must beat it.

People: "Menna" in taps.csv is A2 (woman 30). A1 = woman 26; C1 (7) and C2 (12) are children: evaluation only,
nothing here is tuned. C1 / C2 game runs (R3) were held in landscape.

Usage: python -m ml.blink.session_eval_20261211
"""
from __future__ import annotations

import argparse
import statistics
from collections import Counter
from pathlib import Path

from ml.blink.a36_eval import Run, per_minute_mae, read_csv, read_taps, segments

NAMES = {"Menna": "A2"}
EARLY_S, LATE_S = -0.2, 0.8
SHIFTS = [k / 10 for k in range(-30, 31)]
LANDSCAPE = {("C1", "R3"), ("C2", "R3")}
SKIP_S, MIN_LEFT_S = 5.0, 10.0
FPS_TARGET = 14


def with_wall(frames: list[dict], seconds: list[dict]) -> list[dict]:
    """Adds `wall` (s, epoch) to every frame, one offset per segment."""
    fsegs, ssegs = segments(frames), segments(seconds)
    if len(fsegs) != len(ssegs):
        raise ValueError(f"{len(fsegs)} frame segments but {len(ssegs)} second segments")
    out = []
    for fs, ss in zip(fsegs, ssegs):
        offset = statistics.median(int(r["wallMs"]) - int(r["tMs"]) for r in ss)
        out += [{**r, "wall": (int(r["tMs"]) + offset) / 1000} for r in fs]
    return out


def read_runs(rows: list[dict]) -> list[tuple[str, Run]]:
    person = {(r["run"], int(r["startMs"]) / 1000): NAMES.get(r["person"], r["person"]) for r in rows}
    return [(person[(run.name, run.start)], run) for run in read_taps(rows)]


def matches(phone: list[float], taps: list[float]) -> int:
    """Greedy one-to-one matches with tap - phone in [EARLY_S, LATE_S] (both lists sorted)."""
    i = j = n = 0
    while i < len(phone) and j < len(taps):
        d = taps[j] - phone[i]
        if d < EARLY_S - 1e-9:
            j += 1
        elif d > LATE_S + 1e-9:
            i += 1
        else:
            n, i, j = n + 1, i + 1, j + 1
    return n


def best_shift(phone: list[float], taps: list[float]) -> tuple[float, int]:
    """(shift added to the taps, matches): most matches, then the smallest |shift|."""
    scored = [(matches(phone, [t + s for t in taps]), -abs(s), s) for s in SHIFTS]
    n, _, s = max(scored)
    return s, n


def f1(n: int, n_phone: int, n_taps: int) -> float:
    return 2 * n / (n_phone + n_taps) if n_phone + n_taps else 0.0


def chance_f1(phone: list[float], taps: list[float], start: float, stop: float) -> tuple[float, float] | None:
    """(median, 95th percentile) of the best-shift F1 when the taps are rotated 10 s or more inside the run."""
    dur = stop - start
    scores = []
    for k in range(10, int(dur) - 9):
        moved = sorted(start + (t - start + k) % dur for t in taps)
        scores.append(f1(best_shift(phone, moved)[1], len(phone), len(taps)))
    if len(scores) < 10:
        return None
    scores.sort()
    return statistics.median(scores), scores[int(0.95 * (len(scores) - 1))]


def blink_row(run: Run, blinks: list[float]) -> dict:
    phone = [t for t in blinks if run.start <= t <= run.stop]
    shift, n = best_shift(phone, run.taps)
    minutes = (run.stop - run.start) / 60
    mae = per_minute_mae(phone, [t + shift for t in run.taps], run.start, run.stop)
    chance = chance_f1(phone, run.taps, run.start, run.stop)
    return {
        "min": f"{minutes:.2f}",
        "shift_s": f"{shift:+.1f}",
        "tapped/min": f"{len(run.taps) / minutes:.1f}",
        "phone/min": f"{len(phone) / minutes:.1f}",
        "per-min error": "-" if mae is None else f"{mae:.1f}",
        "recall": f"{n / len(run.taps):.2f}" if run.taps else "-",
        "precision": f"{n / len(phone):.2f}" if phone else "-",
        "false/min": f"{(len(phone) - n) / minutes:.1f}",
        "F1": f"{f1(n, len(phone), len(run.taps)):.2f}",
        "F1 shift 0": f"{f1(matches(phone, run.taps), len(phone), len(run.taps)):.2f}",
        "chance F1 med / p95": "-" if chance is None else f"{chance[0]:.2f} / {chance[1]:.2f}",
    }


def table(title: str, rows: list[dict]) -> None:
    print(f"\n## {title}\n")
    if not rows:
        print("(no runs)")
        return
    cols = list(rows[0])
    print("| " + " | ".join(cols) + " |")
    print("|" + "---|" * len(cols))
    for r in rows:
        print("| " + " | ".join(str(r[c]) for c in cols) + " |")


def inside(rows: list[dict], a: float, b: float) -> list[dict]:
    return [r for r in rows if a <= r["wall"] <= b]


def med(values: list[float], digits: int = 3) -> str:
    return f"{statistics.median(values):.{digits}f}" if values else "-"


def eye_mean(rows: list[dict], name: str) -> list[float]:
    """Per face frame, the mean of the left and right column."""
    return [(float(r[f"{name}_left"]) + float(r[f"{name}_right"])) / 2
            for r in rows if r["face"] == "1" and r.get(f"{name}_left") and r.get(f"{name}_right")]


def window_row(person: str, run: Run, frames: list[dict], seconds: list[dict]) -> dict:
    f, s = inside(frames, run.start, run.stop), inside(seconds, run.start, run.stop)
    pct = lambda k: f"{100 * sum(r[k] == '1' for r in f) / len(f):.0f}" if f else "-"
    reasons = Counter(r["reason"] for r in f if r["reason"]).most_common(3)
    return {
        "person": person, "run": run.name, "sec": f"{run.stop - run.start:.0f}", "frames": len(f),
        "face %": pct("face"), "reliable %": pct("reliable"),
        "top reasons (% of frames)": ", ".join(f"{k} {100 * v / len(f):.0f}" for k, v in reasons) or "-",
        "fps10 median": med([float(r["fps10"]) for r in s if r["fps10"]], 1),
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--session", type=Path, default=Path("ml/data/raw/session_2026-12-11"))
    a = ap.parse_args(argv)
    logs = a.session / "phone_logs" / "signal_log"
    raw_frames = [r for p in sorted(logs.glob("frames_*.csv")) for r in read_csv(p)]
    seconds = [r for p in sorted(logs.glob("seconds_*.csv")) for r in read_csv(p)]
    frames = with_wall(raw_frames, seconds)
    seconds = [{**r, "wall": int(r["wallMs"]) / 1000} for r in seconds]
    runs = read_runs(read_csv(a.session / "taps_clean.csv"))
    blinks = sorted(r["wall"] for r in frames if r["blink"] == "1")

    print(f"segments: {len(segments(raw_frames))} | detector during the log: {dict(Counter(r['detector'] for r in seconds))}"
          f" | frames with a cnnScore: {sum(r.get('cnnScore', '') != '' for r in frames)}")

    table("Every run window", [window_row(p, r, frames, seconds) for p, r in runs])

    reading = [(p, r) for p, r in runs if r.name in ("R1", "R2", "R3")]
    label = lambda p, r: {"person": p, "run": "game-landscape" if (p, r.name) in LANDSCAPE else r.name}
    table("Blinks (phone column `blink`)", [{**label(p, r), **blink_row(r, blinks)} for p, r in reading])

    rows = []
    for p, r in reading:
        f = inside(frames, r.start, r.stop)
        rows.append({**label(p, r), "face frames": sum(x["face"] == "1" for x in f),
                     "look_down median": med(eye_mean(f, "look_down")), "iris_v median": med(eye_mean(f, "iris_v"), 4)})
    table("Gaze columns per reading / video / game run (to compare landscape with portrait)", rows)

    rows = []
    for p, r in runs:
        if r.name != "LD":
            continue
        if not r.marks:
            rows.append({"person": p, "frames before / after": "-", "look_down before -> after": "no mark",
                         "iris_v before -> after": "no mark", "result": "cannot tell"})
            continue
        mark = sorted(r.marks)[0]
        before = inside(frames, r.start, mark - 0.5)
        after = inside(frames, mark + 0.5, min(mark + 5.5, r.stop))
        ld0, ld1 = eye_mean(before, "look_down"), eye_mean(after, "look_down")
        iv0, iv1 = eye_mean(before, "iris_v"), eye_mean(after, "iris_v")
        if min(len(ld0), len(ld1), len(iv0), len(iv1)) < 10:
            result = "too few face frames"
        else:
            up = lambda x, y: statistics.median(y) > statistics.median(x)
            result = ("look_down " + ("rose" if up(ld0, ld1) else "fell") + ", iris_v "
                      + ("rose" if up(iv0, iv1) else "fell (sign flipped)"))
        rows.append({"person": p, "frames before / after": f"{len(ld0)} / {len(ld1)}",
                     "look_down before -> after": f"{med(ld0)} -> {med(ld1)}",
                     "iris_v before -> after": f"{med(iv0, 4)} -> {med(iv1, 4)}", "result": result})
    table("LD: look-down check (medians of the two-eye mean; after = 0.5 to 5.5 s after the first mark)", rows)

    rows = []
    for p, r in runs:
        if r.name != "LE":
            continue
        f = [x for x in inside(frames, r.start, r.stop) if x["face"] == "1"]
        left, right = [float(x["blinkL"]) for x in f], [float(x["blinkR"]) for x in f]
        p90 = lambda v: f"{sorted(v)[int(0.9 * (len(v) - 1))]:.3f}" if v else "-"
        rows.append({"person": p, "sec": f"{r.stop - r.start:.1f}", "face frames": len(f),
                     "blinkL median / p90": f"{med(left)} / {p90(left)}",
                     "blinkR median / p90": f"{med(right)} / {p90(right)}"})
    table("LE: left eye closed", rows)

    rows = []
    for p, r in runs:
        if not r.name.startswith("D"):
            continue
        true_cm = int(r.name[1:])
        left_s = r.stop - r.start - SKIP_S
        d = [float(x["distanceCm"]) for x in inside(seconds, r.start + SKIP_S, r.stop) if x["distanceCm"]]
        m = statistics.median(d) if d else None
        rows.append({"person": p, "group": "child" if p.startswith("C") else "adult", "true cm": true_cm,
                     "seconds left after 5 s": f"{max(left_s, 0):.1f}", "seconds with a distance": len(d),
                     "median cm": "-" if m is None else f"{m:.1f}",
                     "error cm": "-" if m is None else f"{m - true_cm:+.1f}",
                     "status": "too short" if left_s < MIN_LEFT_S else ("no data" if m is None else "ok")})
    table("Distance (D runs, first 5 s skipped)", rows)
    summary = []
    for group in ("adult", "child"):
        for status in ("ok", "too short"):
            e = [float(x["error cm"]) for x in rows if x["group"] == group and x["status"] == status and x["error cm"] != "-"]
            if e:
                summary.append({"group": group, "runs": status, "n": len(e), "bias cm": f"{statistics.mean(e):+.1f}",
                                "mean abs error cm": f"{statistics.mean(map(abs, e)):.1f}"})
    table("Distance summary", summary)

    rows = []
    for person in dict.fromkeys(p for p, _ in runs):
        v = [float(x["fps10"]) for p, r in runs if p == person for x in inside(seconds, r.start, r.stop) if x["fps10"]]
        rows.append({"person": person, "fps10 median": med(v, 1), "target": FPS_TARGET,
                     "seconds at or above target %": f"{100 * sum(x >= FPS_TARGET for x in v) / len(v):.0f}" if v else "-",
                     "inferMs": "not in the CSV log (logcat only)"})
    table("Speed per person", rows)


if __name__ == "__main__":
    main()
