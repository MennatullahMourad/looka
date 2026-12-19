"""Distance with NO ruler calibration on the ruler runs of session 2026-12-11 (development data).

    d = focal_px * IRIS_MM / irisPx        IRIS_MM in {11.2, 11.7}

compared with the true cm (run name D20..D50) and with the distanceCm the app logged.

The signal log has no focal column. The app uses focal_mm / sensor_long_mm * image_long_px (Distance.focalPx)
and prints focal_mm / sensor_mm to logcat only. So by default focal_px is recovered from the log itself:
focal_px = distanceCm * (that second's median irisPx) / 1.17 cm, median over all seconds. This is right ONLY if
the phone was never ruler-calibrated (the CSV does not say); otherwise pass --focal-px.

Inputs (never in git): <session>/phone_logs/signal_log/{frames,seconds}_*.csv and <session>/taps.csv
(taps_clean.csv is used instead when it exists).

Usage: python -m ml.distance.auto_iris_eval [--session DIR] [--focal-px F] [--people C1,C2,Menna]
"""
from __future__ import annotations

import argparse
import statistics
from pathlib import Path

from ml.blink.a36_eval import read_csv
from ml.blink.session_eval_20261211 import NAMES, inside, read_runs, table, with_wall

APP_IRIS_MM = 11.7  # Distance.AVERAGE_IRIS_CM in the app
IRIS_MMS = (11.2, 11.7)
TRUE_CM = (20, 30, 40, 50)
SKIP_S, SHORT_S = 5.0, 10.0  # SHORT_S: less than this left after the skip is reported apart
METHODS = [f"auto-{mm}" for mm in IRIS_MMS] + ["app"]


def distance_cm(focal_px: float, iris_mm: float, iris_px: float) -> float:
    return focal_px * (iris_mm / 10) / iris_px


def reliable_iris(frames: list[dict]) -> list[float]:
    return [float(r["irisPx"]) for r in frames if r["reliable"] == "1" and r["irisPx"]]


def recover_focal_px(frames: list[dict], seconds: list[dict]) -> list[float]:
    """One estimate per second that has a logged distance (frames and seconds carry `wall` in s)."""
    frames = sorted((r for r in frames if r["reliable"] == "1" and r["irisPx"]), key=lambda r: r["wall"])
    out, i = [], 0
    for s in sorted(seconds, key=lambda r: r["wall"]):
        iris = []
        while i < len(frames) and frames[i]["wall"] <= s["wall"]:
            if frames[i]["wall"] > s["wall"] - 1.0:
                iris.append(float(frames[i]["irisPx"]))
            i += 1
        if iris and s["distanceCm"]:
            # the app takes the upper middle value of the second's iris sizes (EyeSignals.tick)
            out.append(float(s["distanceCm"]) * sorted(iris)[len(iris) // 2] / (APP_IRIS_MM / 10))
    return out


def run_row(run, frames: list[dict], seconds: list[dict], focal_px: float) -> dict:
    """Medians of one ruler run after the first SKIP_S seconds. Missing values are None."""
    start = run.start + SKIP_S
    left = max(run.stop - start, 0.0)
    iris = reliable_iris(inside(frames, start, run.stop)) if left else []
    logged = [float(r["distanceCm"]) for r in inside(seconds, start, run.stop) if r["distanceCm"]] if left else []
    values = {f"auto-{mm}": statistics.median(distance_cm(focal_px, mm, p) for p in iris) if iris else None
              for mm in IRIS_MMS}
    values["app"] = statistics.median(logged) if logged else None
    status = "too short" if left < SHORT_S else ("ok" if iris else "no data")
    return {"left_s": left, "frames": len(iris), "status": status, **values}


def errors(rows: list[dict]) -> list[dict]:
    """MAE and bias per group, run status and method."""
    out = []
    for group in ("adult", "child"):
        for status in ("ok", "too short"):
            for m in METHODS:
                e = [r[m] - r["true"] for r in rows if r["group"] == group and r["status"] == status and r[m] is not None]
                if e:
                    out.append({"group": group, "runs": status, "method": m, "n runs": len(e),
                                "MAE cm": f"{statistics.mean(map(abs, e)):.1f}", "bias cm": f"{statistics.mean(e):+.1f}"})
    return out


def fmt(v: float | None) -> str:
    return "-" if v is None else f"{v:.1f}"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--session", type=Path, default=Path("ml/data/raw/session_2026-12-11"))
    ap.add_argument("--focal-px", type=float, help="focal length of the analysis image in px (default: from the log)")
    ap.add_argument("--people", default="C1,C2,Menna", help="names as in the taps file")
    a = ap.parse_args(argv)

    logs = a.session / "phone_logs" / "signal_log"
    taps = a.session / "taps_clean.csv"
    if not taps.exists():
        taps = a.session / "taps.csv"
    frame_files, second_files = sorted(logs.glob("frames_*.csv")), sorted(logs.glob("seconds_*.csv"))
    if not (frame_files and second_files and taps.exists()):
        raise SystemExit(f"data missing: need {logs}/frames_*.csv, seconds_*.csv and {a.session}/taps.csv")

    frames = with_wall([r for p in frame_files for r in read_csv(p)], [r for p in second_files for r in read_csv(p)])
    seconds = [{**r, "wall": int(r["wallMs"]) / 1000} for p in second_files for r in read_csv(p)]
    runs = read_runs(read_csv(taps))

    if a.focal_px:
        focal = a.focal_px
        print(f"focal_px = {focal:.1f} (given) | taps: {taps.name}")
    else:
        est = sorted(recover_focal_px(frames, seconds))
        if not est:
            raise SystemExit("no second with both a distance and an iris size: pass --focal-px")
        focal = statistics.median(est)
        p5, p95 = est[int(0.05 * (len(est) - 1))], est[int(0.95 * (len(est) - 1))]
        print(f"focal_px = {focal:.1f} (recovered from {len(est)} seconds, p5-p95 {p5:.1f}-{p95:.1f}; "
              f"assumes no ruler calibration) | taps: {taps.name}")

    rows = []
    for name in (x.strip() for x in a.people.split(",")):
        person = NAMES.get(name, name)
        for true_cm in TRUE_CM:
            base = {"person": name, "group": "child" if person.startswith("C") else "adult", "true": true_cm}
            found = [r for p, r in runs if p == person and r.name == f"D{true_cm}"]
            if not found:
                rows.append({**base, "left_s": 0.0, "frames": 0, "status": "run missing", **dict.fromkeys(METHODS)})
            rows += [{**base, **run_row(r, frames, seconds, focal)} for r in found]

    table("Distance per person and ruler run (cm, first 5 s skipped)", [
        {"person": r["person"], "true cm": r["true"], **{m: fmt(r[m]) for m in METHODS},
         "s left": f"{r['left_s']:.1f}", "frames": r["frames"], "status": r["status"]} for r in rows])
    table("Error against the ruler", errors(rows))


if __name__ == "__main__":
    main()
