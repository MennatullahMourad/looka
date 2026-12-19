r"""grey-001 (Task 2, 2026-11-23): offline simulation of a grey zone vs the fixed 30 cm threshold.

SIMULATION ONLY -- distance.py / classify_too_close are NOT changed. Uses the same estimates as
dist-001 / dist-002 (photo_ruler_check.evaluate, calibration at 40 cm, iris_px.py limits untouched):
  - own-iris calibration per person, test photos only (calibration photos excluded);
  - 1.17 cm fallback: each person's photos with each OTHER person's focal (assumption: the reference
    person's iris = 1.17 cm). With brother + sister this is exactly grey-001: sister with the brother's
    focal (= dist-002) and brother with the sister's focal (the mirror case).

Rules compared (truth: too close = true_cm < 30, exactly 30 = ok, as in CONTRACT/distance.py):
  fixed : estimate < 30 -> too_close, else ok
  grey  : estimate < 27 -> too_close, estimate > 33 -> ok, else not_sure   (27/33 given by Shaimaa)
Counts: false too_close (truly ok, said too_close), false ok (truly too close, said ok), not_sure.

"Median over frames": only distances with more than one test photo of the same set count (in grey-001
only the sister: 2 each at 20/25/30/50). They are separate shots, not consecutive video frames, and the
median of 2 values = their mean.

Usage (D:\looka-venv, 8.3 short paths):
    python -m ml.distance.sim_grey_zone --model <face_landmarker.task> --person brother=<dir> --person sister=<dir>
    python -m ml.distance.sim_grey_zone --model <face_landmarker.task> --brother <dir> --sister <dir>   (old form)
"""
from __future__ import annotations

import statistics

from ml.distance.iris_stats import add_people_args, people_from_args
from ml.distance.photo_ruler_check import evaluate, fallback_focal_px, list_photos, measure_photo

LOW_CM, HIGH_CM, FIXED_CM = 27.0, 33.0, 30.0
FALLBACK_IRIS_CM = 1.17


def fixed_rule(est: float) -> str:
    return "too_close" if est < FIXED_CM else "ok"


def grey_rule(est: float, low: float = LOW_CM, high: float = HIGH_CM) -> str:
    if est < low:
        return "too_close"
    if est > high:
        return "ok"
    return "not_sure"


def score(pairs: list[tuple[float, float]], rule) -> dict:
    """pairs (true_cm, est_cm) -> counts of false too_close / false ok / not_sure / correct."""
    out = {"n": len(pairs), "false_too_close": 0, "false_ok": 0, "not_sure": 0, "correct": 0}
    for t, e in pairs:
        truth = "too_close" if t < FIXED_CM else "ok"
        said = rule(e)
        if said == "not_sure":
            out["not_sure"] += 1
        elif said == truth:
            out["correct"] += 1
        elif said == "too_close":
            out["false_too_close"] += 1
        else:
            out["false_ok"] += 1
    return out


def median_by_distance(pairs):
    g = {}
    for t, e in pairs:
        g.setdefault(t, []).append(e)
    return [(t, statistics.median(v)) for t, v in sorted(g.items()) if len(v) > 1]


def pairs_from(res: dict, key: str) -> list[tuple[float, float]]:
    """key 'estimated_cm' (own-iris, test only) or 'fallback_cm' (test only, same photos)."""
    return [(r["true_cm"], r[key]) for r in res["rows"] if not r["calibration"] and r[key] is not None]


def build_sets(rec: dict[str, list[dict]], calib_cm: float) -> tuple[dict, dict]:
    """Pure part (no mediapipe). rec: person -> photo_ruler_check records, in the order given.

    Returns (focals, sets): focals[person] = (focal_px, width) assuming that person's iris = 1.17 cm;
    sets = {label: [(true_cm, est_cm), ...]}: first every person's own-iris set, then for each person
    the fallback with each other person's focal (other people in the order given)."""
    focals = {p: fallback_focal_px(r, calib_cm, FALLBACK_IRIS_CM) for p, r in rec.items()}
    sets = {}
    for p, r in rec.items():
        sets[f"{p} own-iris"] = pairs_from(evaluate(r, calib_cm), "estimated_cm")
    for p, r in rec.items():
        for q in rec:
            if q != p:
                res = evaluate(r, calib_cm, focals[q], FALLBACK_IRIS_CM)
                sets[f"{p} 1.17 fallback, {q}'s focal"] = pairs_from(res, "fallback_cm")
    return focals, sets


def median_sets(sets: dict) -> dict:
    """Median per distance for the sets that have more than one test photo at some distance."""
    med = {k: median_by_distance(v) for k, v in sets.items()}
    return {k: v for k, v in med.items() if v}


def print_table(title: str, sets_: dict) -> None:
    print(f"\n{title}")
    print("| set | n | rule | false too_close | false ok | not_sure | correct |\n|---|---|---|---|---|---|---|")
    tot = {"fixed": {}, "grey": {}}
    for name, pairs in sets_.items():
        if not pairs:
            print(f"| {name} | 0 | - | - | - | - | - |")
            continue
        for rn, rule in (("fixed", fixed_rule), ("grey", grey_rule)):
            s = score(pairs, rule)
            for k, v in s.items():
                tot[rn][k] = tot[rn].get(k, 0) + v
            print(f"| {name} | {s['n']} | {rn} | {s['false_too_close']} | {s['false_ok']} | "
                  f"{s['not_sure']} | {s['correct']} |")
    for rn, s in tot.items():
        if s:
            print(f"| **all** | {s['n']} | {rn} | {s['false_too_close']} | {s['false_ok']} | "
                  f"{s['not_sure']} | {s['correct']} |")


def main(argv=None) -> None:
    import argparse

    ap = argparse.ArgumentParser(description="grey-zone simulation (offline, photos)")
    ap.add_argument("--model", required=True)
    add_people_args(ap)
    ap.add_argument("--calib-cm", type=float, default=40.0)
    args = ap.parse_args(argv)
    people = people_from_args(args)

    rec = {p: [measure_photo(f, args.model) for f in list_photos(d)] for p, d in people}
    focals, sets = build_sets(rec, args.calib_cm)
    print("; ".join(f"focal from {p} (1.17 assumed) {f:.1f} px @ width {w}" for p, (f, w) in focals.items()))
    print("\nper photo (test photos only):")
    print("| set | true_cm | estimate | fixed 30 | grey 27/33 |\n|---|---|---|---|---|")
    for name, pairs in sets.items():
        for t, e in pairs:
            print(f"| {name} | {t:.0f} | {e:.2f} | {fixed_rule(e)} | {grey_rule(e)} |")

    print_table("single photo:", sets)
    med = median_sets(sets)
    print("\nmedian of the test photos at the same distance (only distances with > 1 photo; "
          "separate photos, not video frames; median of 2 = mean):")
    for k, v in med.items():
        print(f"  {k}: " + ", ".join(f"{t:.0f}->{e:.2f}" for t, e in v))
    if med:
        print_table("median over photos:", med)
    else:
        print("  none: no set has more than one test photo at the same distance")


if __name__ == "__main__":
    main()
