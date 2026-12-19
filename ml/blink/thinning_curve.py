"""Thinning curve: how blink detection and blink-RATE error change with the camera frame rate.

PROJECT.md task "Thinning curve". The phone may run slower than 15 fps (hot phone, old phone, CPU
busy), so we measure the k5 CNN, the fair 5-frame MediaPipe baseline and MediaPipe on MPEblink VAL
thinned to each frame rate in --fps (default 4 6 8 10 12 15 20) plus the native rate (~24-25 fps).
No retraining: the same checkpoint and the same mp_temporal model (as fps15-001) at every rate, and
fixed thresholds chosen once on native val (THRESHOLDS in eval_blink_rate.py), as the phone would.
Per rate: PR-AUC, event F1, false alarms / min, and the blink-rate MAE per track (eval_blink_rate).
Note: the k=5 window covers 5 / fps seconds, so at 4 fps it spans 1.25 s - expected to hurt.
Rate columns count blinks like rate15-002: per rate and per method the counting rule (hysteresis +
minimum closed run) is chosen on one half of the val clips and reported on the other half (2-fold over
clips); "mediapipe" = the single-frame blendshape score. Detection columns (PR-AUC, event F1, false
alarms/min) use the fixed native-val thresholds. Test is never read.
Colab cell: ml/notebooks/thinning_curve_colab.py
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

import numpy as np

from ml.blink import baseline_mediapipe as bm
from ml.blink import eval_blink_rate as er
from ml.blink import eval_fps_mpeblink as ef
from ml.blink import mpeblink_data as md
from ml.common import metrics as m
from ml.common.runlog import RunLogger

METHODS = ("cnn", "mp_temporal", "mediapipe")


def at_rate(rows: dict, scores: dict[str, np.ndarray], fps_rows: dict[str, float], truth: dict, rate_fps: float, min_sec: float) -> dict:
    y = rows["blink"].astype(int)
    max_len = max(1, int(round(rate_fps)))  # 1 s of frames
    out: dict[str, dict] = {}
    for name in METHODS:
        s = scores[name]
        thr = er.THRESHOLDS[name]
        pred = (s >= thr).astype(int)
        ev = bm.event_counts(rows, pred, fps_rows)
        runs = [(er.track_key(rows, run[0]), s[run].tolist()) for run in bm.sequences(rows["clip"], rows["person"], rows["frame"])]
        counts, chosen = er.tune_cv(runs, truth, min_sec, max_len)
        tr, pr, _, minutes = er.rate_errors(truth, counts, min_sec)
        rs = er.summary(tr, pr, minutes)
        out[name] = {"pr_auc": m.average_precision(y, s), "event_f1": ev["f1"], "fa_per_min": ev.get("false_alarms_per_min"),
                     "rate_mae": rs["mae"], "rate_bias": rs["bias"], "rate_r": rs["pearson_r"], "tracks": rs["tracks"],
                     "rules": {str(f): list(v) for f, v in chosen.items()}}
    out["rows"] = {"n": int(len(y))}
    return out


def main(argv: Sequence[str] | None = None) -> dict:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--frames", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--fps-file", type=Path, default=None)
    p.add_argument("--fps", type=float, nargs="+", default=[4, 6, 8, 10, 12, 15, 20])
    p.add_argument("--min-sec", type=float, default=20.0)
    p.add_argument("--run-id", required=True)
    p.add_argument("--runs-dir", type=Path, default=None)
    p.add_argument("--commit", default=None)
    p.add_argument("--max-clips", type=int, default=None)
    a = p.parse_args(argv)

    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log = RunLogger(a.run_id, runs_dir=a.runs_dir, commit=a.commit,
                    data_version="MPEblink (Zenodo 7754768) status-0 rows, val official split, thinned per rate")
    if log.path.exists():
        raise FileExistsError(f"{log.path} already exists - choose a new --run-id")
    fps = md.load_fps(a.fps_file or a.frames.parent / "mediapipe_scores.npz")
    cnn, k = ef.cnn_scorer(a.checkpoint, device)
    tr = md.load_split(a.frames, "train", max_clips=a.max_clips, patches=False)
    va = md.load_split(a.frames, "val", max_clips=a.max_clips)
    va["clip"] = va["clip"].astype(str)
    mp_t, l2 = ef.fit_mp_temporal(tr, va, k)
    truth = er.truth_per_track(va, fps)

    def score_all(rows: dict) -> dict[str, np.ndarray]:
        return {"cnn": cnn(rows), "mp_temporal": mp_t(rows), "mediapipe": bm.blink_score(rows["bs_left"], rows["bs_right"])}

    res: dict[str, object] = {"k": k, "mp_temporal_l2": l2, "thresholds": er.THRESHOLDS}
    native_fps = float(np.median([fps[c] for c in np.unique(va["clip"])]))
    res["native"] = at_rate(va, score_all(va), fps, truth, native_fps, a.min_sec)
    for f in sorted(a.fps):
        rows = md.thin_to_fps(va, fps, f)
        res[f"{f:g}"] = at_rate(rows, score_all(rows), {c: min(v, f) for c, v in fps.items()}, truth, f, a.min_sec)
        print(f"  {f:g} fps done ({len(rows['blink']):,} rows)")

    keys = [f"{f:g}" for f in sorted(a.fps)] + ["native"]
    print(f"\nMPEblink val, k={k}, fixed thresholds {er.THRESHOLDS}; rate MAE per track >= {a.min_sec:g} s (blinks/min)")
    print("| fps | rows | PR-AUC cnn / mp_t / mp | event F1 cnn / mp_t / mp | FA/min cnn / mp_t / mp | rate MAE cnn / mp_t / mp |")
    print("|---|---|---|---|---|---|")
    for key in keys:
        r = res[key]
        cell = lambda f, fmt: " / ".join(("n/a" if r[n][f] is None else format(r[n][f], fmt)) for n in METHODS)  # noqa: E731
        label = f"native (~{native_fps:.0f})" if key == "native" else key
        print(f"| {label} | {r['rows']['n']:,} | {cell('pr_auc', '.3f')} | {cell('event_f1', '.3f')} | {cell('fa_per_min', '.1f')} | {cell('rate_mae', '.2f')} |")

    log.config.update({"script": "ml/blink/thinning_curve.py", "checkpoint": a.checkpoint.name, "fps": a.fps, "temporal_k": k,
                       "thresholds": er.THRESHOLDS, "min_sec": a.min_sec, "max_clips": a.max_clips, "device": str(device)})
    for key in keys:
        log.log_metrics(f"fps_{key}", {f"{n}_{x}": res[key][n][x] for n in METHODS for x in ("pr_auc", "event_f1", "fa_per_min", "rate_mae")})
    log.add_note("MPEblink val only, test not read; no retraining; detection at fixed native-val thresholds; rate with the counting "
                 "rule chosen on the other half of the clips (2-fold); thinning = picked frames of 24-25 fps video, not a real slow "
                 "camera; short tracks; actor overlap not verified")
    if a.max_clips:
        log.add_note(f"SMOKE RUN ({a.max_clips} clips)")
    print(f"\nsaved {log.save()}")
    return res


if __name__ == "__main__":
    main()
