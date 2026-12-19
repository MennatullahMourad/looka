"""Apply the quality rules offline to a session's frames_*.csv and print counts per run. No tuning here:
the thresholds come only from quality_config.json and there is no option to change them.

A "run" is one service run: a new one starts in each file and wherever tMs goes back. Counts are of
window_s windows that have at least one frame. lux_rule is not applied (the log has no lux column), and
the "covered lens" rule needs a gray_std column that the app does not write yet.

Usage: python -m ml.quality.eval_session SESSION_DIR     (frames_*.csv are searched inside it)
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from ml.quality.session_rules import is_camera_blocked, is_dark, landmark_jitter

CONFIG = Path(__file__).with_name("quality_config.json")


def load_config(path: Path = CONFIG) -> dict:
    return {k: v["value"] for k, v in json.loads(path.read_text(encoding="utf-8")).items()}


def _num(text: str | None) -> float | None:
    return float(text) if text else None


def read_runs(path: Path) -> list[list[dict]]:
    """The frames of one CSV, cut where tMs goes back."""
    runs: list[list[dict]] = []
    last = None
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            t = int(r["tMs"])
            if last is None or t < last:
                runs.append([])
            last = t
            runs[-1].append({"tMs": t, "face": r["face"] == "1", "brightness": float(r["brightness"]),
                             "gray_std": _num(r.get("gray_std")), "irisPx": _num(r.get("irisPx")),
                             "headDeg": _num(r.get("headDeg"))})
    return runs


def count_run(frames: list[dict], cfg: dict) -> dict:
    window_ms = int(cfg["window_s"] * 1000)
    history_ms = int((max(cfg["blocked_cover_s"], cfg["blocked_no_face_s"]) + cfg["window_s"]) * 1000)
    bins: dict[int, list[int]] = {}
    for i, f in enumerate(frames):
        bins.setdefault((f["tMs"] - frames[0]["tMs"]) // window_ms, []).append(i)

    out = {"frames": len(frames), "windows": len(bins), "dark": 0, "blocked": 0, "jitter high": 0, "jitter n/a": 0}
    start = 0
    for idx in bins.values():
        window = [frames[i] for i in idx]
        end = window[-1]["tMs"]
        while frames[start]["tMs"] < end - history_ms:
            start += 1
        out["dark"] += is_dark([f["brightness"] for f in window], cfg["dark_mean"])
        out["blocked"] += is_camera_blocked(frames[start:idx[-1] + 1], cfg)
        score = landmark_jitter([f["irisPx"] for f in window], [f["headDeg"] for f in window], cfg)
        if score is None:
            out["jitter n/a"] += 1
        else:
            out["jitter high"] += score >= cfg["jitter_high_score"]
    return out


def evaluate(session: Path, cfg: dict) -> list[dict]:
    rows = []
    for path in sorted(session.rglob("frames_*.csv")):
        for n, frames in enumerate(read_runs(path), 1):
            rows.append({"file": path.name, "run": n, **count_run(frames, cfg)})
    return rows


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("session", type=Path)
    rows = evaluate(ap.parse_args(argv).session, load_config())
    if not rows:
        raise SystemExit("no frames_*.csv rows found in that folder")
    cols = list(rows[0])
    print("| " + " | ".join(cols) + " |")
    print("|" + "---|" * len(cols))
    for r in rows:
        print("| " + " | ".join(str(r[c]) for c in cols) + " |")


if __name__ == "__main__":
    main()
