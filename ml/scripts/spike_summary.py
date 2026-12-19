"""Summarise A36 spike run-2 timing traces (pulled from the phone with adb).

Reads pairs <run>_frames.csv / <run>_events.csv written by app/android-spike (TraceWriter.kt):
  frames: frame_timestamp_ms,result_timestamp_ms,infer_ms,face_detected,delegate,target_fps
  events: timestamp_ms,wall_ms,event,detail      (timestamps = elapsedRealtime ms)
Raw traces stay local in ml/data/raw/a36_traces/ (gitignored). Only timestamps and a face yes/no flag are in them.

Per run: duration, effective fps (results per wall-clock second: mean / min / % of seconds with 0),
infer_ms (frame -> result, includes bitmap conversion and queueing) median / p95 / max, camera-lost
intervals (events) and frame gaps > 1 s (frames), battery start/end/drop, temperature, delegate.

Usage:  python ml/scripts/spike_summary.py [--dir DIR] [--markdown]
"""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_DIR = Path(__file__).resolve().parents[1] / "data" / "raw" / "a36_traces"
FRAME_GAP_MS = 1000


def kv(detail):
    """'level=80 temp_c=31.0 plugged=false' -> dict."""
    return dict(re.findall(r"(\w+)=(\S+)", str(detail)))


def summarise(frames_path):
    run = frames_path.name[: -len("_frames.csv")]
    fr = pd.read_csv(frames_path)
    ev_path = frames_path.with_name(run + "_events.csv")
    ev = pd.read_csv(ev_path) if ev_path.exists() else pd.DataFrame(columns=["timestamp_ms", "event", "detail"])

    def first(name):
        rows = ev[ev["event"] == name]
        return rows.iloc[0] if len(rows) else None

    start = first("run_start")
    stop_rows = ev[ev["event"] == "run_stop"]
    t0 = start["timestamp_ms"] if start is not None else fr["frame_timestamp_ms"].min()
    t1 = stop_rows["timestamp_ms"].iloc[-1] if len(stop_rows) else fr["result_timestamp_ms"].max()
    out = {"run": run, "duration_s": (t1 - t0) / 1000, "stopped_cleanly": bool(len(stop_rows))}
    cfg = kv(start["detail"]) if start is not None else {}
    out["label"] = cfg.get("label", "?")
    out["target_fps"] = cfg.get("target_fps", fr["target_fps"].iloc[0] if len(fr) else "?")
    out["delegate_requested"] = cfg.get("delegate_requested", "?")
    dl = ev[ev["event"] == "delegate"]
    out["delegate_used"] = kv(dl["detail"].iloc[-1]).get("used", "?") if len(dl) else "?"
    out["delegate_reason"] = str(dl["detail"].iloc[-1]).split("reason=", 1)[-1] if len(dl) else ""
    out["delegate_in_frames"] = ",".join(sorted(fr["delegate"].astype(str).unique())) if len(fr) else ""

    # effective fps = results per second over the run (seconds with no result count as 0)
    n_sec = int(np.floor((t1 - t0) / 1000))
    if n_sec > 0 and len(fr):
        sec = ((fr["result_timestamp_ms"] - t0) // 1000).astype(int)
        counts = np.bincount(sec[(sec >= 0) & (sec < n_sec)], minlength=n_sec)
        out.update(fps_mean=counts.mean(), fps_min=counts.min(), zero_fps_seconds_pct=100 * (counts == 0).mean())
    out["results"] = len(fr)
    if len(fr):
        inf = fr["infer_ms"].to_numpy(dtype=float)
        out.update(infer_median=np.median(inf), infer_p95=np.percentile(inf, 95), infer_max=inf.max(),
                   face_pct=100 * fr["face_detected"].mean())
        gaps = np.diff(np.sort(fr["frame_timestamp_ms"].to_numpy()))
        big = gaps[gaps > FRAME_GAP_MS]
        out.update(frame_gaps=len(big), frame_gap_s=big.sum() / 1000)

    # camera-lost intervals from events; an interval still open at the end runs until run stop
    lost_n, lost_ms, open_at = 0, 0.0, None
    for _, r in ev.sort_values("timestamp_ms").iterrows():
        if r["event"] == "camera_lost_start":
            open_at = r["timestamp_ms"]
        elif r["event"] == "camera_lost_end" and open_at is not None:
            lost_n += 1
            lost_ms += r["timestamp_ms"] - open_at
            open_at = None
    if open_at is not None:
        lost_n += 1
        lost_ms += t1 - open_at
    out.update(camera_lost=lost_n, camera_lost_s=lost_ms / 1000)
    out["screen_events"] = int(ev["event"].isin(["screen_off", "screen_on", "unlocked"]).sum())
    stop = kv(stop_rows["detail"].iloc[-1]) if len(stop_rows) else {}
    out["skipped_frames"] = stop.get("skipped", "?")
    out["accepted_frames"] = stop.get("accepted", "?")

    bat = ev[ev["event"] == "battery"]
    if len(bat):
        b0, b1 = kv(bat["detail"].iloc[0]), kv(bat["detail"].iloc[-1])
        out.update(battery_start=int(b0["level"]), battery_end=int(b1["level"]),
                   battery_drop=int(b0["level"]) - int(b1["level"]),
                   temp_start=float(b0["temp_c"]), temp_end=float(b1["temp_c"]),
                   max_thermal=max(int(kv(d).get("thermal", 0)) for d in bat["detail"]),
                   charging=any(kv(d).get("plugged") == "true" for d in bat["detail"]))
        cur = [abs(int(kv(d)["current_ua"])) for d in bat["detail"] if "current_ua" in kv(d)]
        out["current_ma_mean"] = np.mean(cur) / 1000 if cur else np.nan
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dir", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--markdown", action="store_true", help="also print a Markdown table for RESULTS.md")
    args = parser.parse_args()

    files = sorted(args.dir.rglob("*_frames.csv"))
    if not files:
        raise SystemExit(f"no *_frames.csv in {args.dir}")
    runs = [summarise(f) for f in files]
    for r in runs:
        print("=" * 90)
        print(f"{r['run']}  (label {r['label']}, target {r['target_fps']} fps, delegate requested "
              f"{r['delegate_requested']} -> used {r['delegate_used']}; reason: {r['delegate_reason']})")
        print(f"  duration {r['duration_s']:.0f} s, stopped cleanly: {r['stopped_cleanly']}, results {r['results']}, "
              f"accepted {r['accepted_frames']}, skipped {r['skipped_frames']}")
        if "fps_mean" in r:
            print(f"  effective fps mean {r['fps_mean']:.1f}, min {r['fps_min']}, seconds with 0 results "
                  f"{r['zero_fps_seconds_pct']:.1f} %")
        if "infer_median" in r:
            print(f"  infer_ms median {r['infer_median']:.0f}, p95 {r['infer_p95']:.0f}, max {r['infer_max']:.0f}; "
                  f"face in {r['face_pct']:.1f} % of results; delegate column: {r['delegate_in_frames']}")
            print(f"  frame gaps > {FRAME_GAP_MS} ms: {r['frame_gaps']} ({r['frame_gap_s']:.1f} s)")
        print(f"  camera-lost intervals: {r['camera_lost']} ({r['camera_lost_s']:.1f} s); screen events {r['screen_events']}")
        if "battery_start" in r:
            print(f"  battery {r['battery_start']} % -> {r['battery_end']} % (drop {r['battery_drop']}), "
                  f"temp {r['temp_start']:.1f} -> {r['temp_end']:.1f} °C, max thermal status {r['max_thermal']}, "
                  f"mean |current| {r['current_ma_mean']:.0f} mA, charging during run: {r['charging']}")

    if args.markdown:
        print("\n| Run | Delegate (req → used) | Target fps | Duration s | fps mean / min | infer ms median / p95 / max "
              "| Camera lost (n / s) | Frame gaps > 1 s (n / s) | Battery % start → end | Temp °C | Charging |")
        print("|---|---|---|---|---|---|---|---|---|---|---|")
        for r in runs:
            print(f"| {r['label']} | {r['delegate_requested']} → {r['delegate_used']} | {r['target_fps']} "
                  f"| {r['duration_s']:.0f} | {r.get('fps_mean', np.nan):.1f} / {r.get('fps_min', '-')} "
                  f"| {r.get('infer_median', np.nan):.0f} / {r.get('infer_p95', np.nan):.0f} / {r.get('infer_max', np.nan):.0f} "
                  f"| {r['camera_lost']} / {r['camera_lost_s']:.1f} | {r.get('frame_gaps', '-')} / {r.get('frame_gap_s', 0):.1f} "
                  f"| {r.get('battery_start', '?')} → {r.get('battery_end', '?')} "
                  f"| {r.get('temp_start', np.nan):.1f} → {r.get('temp_end', np.nan):.1f} | {r.get('charging', '?')} |")


if __name__ == "__main__":
    main()
