"""MediaPipe blendshape-threshold blink baseline on MPEblink (PROJECT.md decision 2026-11-03).

What it measures: how well MediaPipe's own `eyeBlinkLeft` / `eyeBlinkRight` blendshape scores,
with one threshold, find blink frames. Every LOOKA blink model must beat this on the same frames
(the model is run through the same eye-crop step, ml/scripts/eye_crop.py).

Input: one small file made on Colab from the processed MPEblink folder (the cell is in
docs/DATASETS.md -> MPEblink -> "scores file"): `mediapipe_scores.npz` with one row per
(frame, person) where MediaPipe found the labelled face (status 0):
    split (str: val / test), clip (str), person, frame, blink (0/1), bs_left, bs_right,
    eye_w_min (smaller eye-crop width in source pixels), and optionally fps_clip / fps_value.

Protocol
  * score = mean of the two blendshape scores (both eyes blink together; fixed before looking
    at results).
  * the threshold is chosen on **val** only (best frame F1), then applied unchanged.
  * **test is read only with --final** (for the report), like RT-BENE fold 3.
  * frame metrics (precision / recall / F1, PR-AUC) and event metrics (a blink = consecutive
    blink frames, IoU >= 0.5). Rows are split into sequences per (clip, person) and broken where
    frames are missing (no face), so an event never jumps over a gap. False alarms per minute
    need the clip fps; without it they are left out (never guessed).
  * a second row keeps only frames with eye_w_min >= --min-eye-px (default 20): small eyes are
    a known weak spot (DATASETS.md: p10 of the smaller eye box is 14-19 px).

Usage (from the repo root):
    python -m ml.blink.baseline_mediapipe --scores ml/data/mpeblink/mediapipe_scores.npz --run-id mp-001
    python -m ml.blink.baseline_mediapipe --scores ... --run-id mp-final-001 --final   # report only
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Mapping

import numpy as np

from ml.common import metrics as m
from ml.common.runlog import RunLogger

REQUIRED = ("split", "clip", "person", "frame", "blink", "bs_left", "bs_right", "eye_w_min")


def load_scores(path: Path) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """Columns of the scores file + {clip: fps} (empty if the file has no fps)."""
    with np.load(path, allow_pickle=False) as z:
        missing = [k for k in REQUIRED if k not in z]
        if missing:
            raise ValueError(f"{path} is missing columns {missing}")
        cols = {k: z[k] for k in REQUIRED}
        fps = {}
        if "fps_clip" in z and "fps_value" in z:
            fps = {str(c): float(v) for c, v in zip(z["fps_clip"], z["fps_value"]) if v > 0}
    n = len(cols["blink"])
    if any(len(v) != n for v in cols.values()):
        raise ValueError("columns have different lengths")
    return cols, fps


def blink_score(bs_left: np.ndarray, bs_right: np.ndarray) -> np.ndarray:
    """Mean of the two eyes' blendshape scores (0 = open, 1 = closed)."""
    s = (bs_left.astype(np.float64) + bs_right.astype(np.float64)) / 2.0
    if np.isnan(s).any():
        raise ValueError("NaN blendshape score on a status-0 row (the scores file is broken)")
    return s


def select(cols: Mapping[str, np.ndarray], mask: np.ndarray) -> dict[str, np.ndarray]:
    return {k: v[mask] for k, v in cols.items()}


def sequences(clip: np.ndarray, person: np.ndarray, frame: np.ndarray) -> list[np.ndarray]:
    """Row indices of each run of consecutive frames of one (clip, person), in frame order."""
    order = np.lexsort((frame, person, clip))
    runs: list[np.ndarray] = []
    start = 0
    for i in range(1, len(order) + 1):
        end_of_run = (
            i == len(order)
            or clip[order[i]] != clip[order[i - 1]]
            or person[order[i]] != person[order[i - 1]]
            or frame[order[i]] != frame[order[i - 1]] + 1
        )
        if end_of_run:
            runs.append(order[start:i])
            start = i
    return [r for r in runs if len(r)]


def event_counts(
    cols: Mapping[str, np.ndarray], pred: np.ndarray, fps: Mapping[str, float], iou_thr: float = 0.5
) -> dict[str, float]:
    """Pooled event tp / fp / fn over all sequences; false alarms per minute if every clip has fps."""
    tp = fp = fn = 0
    minutes = 0.0
    all_fps = True
    for run in sequences(cols["clip"], cols["person"], cols["frame"]):
        t_ev = m.events_from_frames(cols["blink"][run])
        p_ev = m.events_from_frames(pred[run])
        k = len(m.match_events(t_ev, p_ev, iou_thr))
        tp, fp, fn = tp + k, fp + len(p_ev) - k, fn + len(t_ev) - k
        f = fps.get(str(cols["clip"][run[0]]))
        if f is None:
            all_fps = False
        else:
            minutes += len(run) / f / 60.0
    precision, recall, f1 = m.precision_recall_f1(tp, fp, fn)
    out: dict[str, float] = {"tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall, "f1": f1, "iou_thr": iou_thr}
    if all_fps and minutes > 0:
        out["false_alarms_per_min"] = fp / minutes
    return out


def evaluate(cols: Mapping[str, np.ndarray], threshold: float, fps: Mapping[str, float]) -> dict[str, object]:
    score = blink_score(cols["bs_left"], cols["bs_right"])
    y = cols["blink"].astype(int)
    pred = (score >= threshold).astype(int)
    return {
        "rows": int(len(y)),
        "blink_share": float(y.mean()) if len(y) else 0.0,
        "frame": m.frame_metrics(y, pred),
        "pr_auc": m.average_precision(y, score),
        "event": event_counts(cols, pred, fps),
    }


def lag_scan(cols: Mapping[str, np.ndarray], lags: range = range(-6, 7)) -> dict[int, float]:
    """PR-AUC of the score shifted by `lag` frames inside each sequence (label[f] vs score[f + lag]).

    A sanity check for frame alignment between the annotations and the decoded video: if the best
    lag is clearly not 0, labels and frames are off by that many frames (a bug to fix before any
    result is reported). Rows without a partner at that lag are left out.
    """
    score = blink_score(cols["bs_left"], cols["bs_right"])
    y = cols["blink"].astype(int)
    runs = sequences(cols["clip"], cols["person"], cols["frame"])
    out: dict[int, float] = {}
    for lag in lags:
        ys, ss = [], []
        for run_idx in runs:
            n = len(run_idx)
            if n <= abs(lag):
                continue
            if lag >= 0:
                ys.append(y[run_idx[: n - lag]]); ss.append(score[run_idx[lag:]])
            else:
                ys.append(y[run_idx[-lag:]]); ss.append(score[run_idx[: n + lag]])
        out[lag] = m.average_precision(np.concatenate(ys), np.concatenate(ss)) if ys else float("nan")
    return out


def run(scores: Path, run_id: str, final: bool, min_eye_px: float, save: bool = True) -> dict[str, object]:
    cols, fps = load_scores(scores)
    split = cols["split"].astype(str)
    val = select(cols, split == "val")
    if len(val["blink"]) == 0:
        raise ValueError("no val rows: the threshold must be chosen on val")
    threshold, val_f1 = m.best_f1_threshold(val["blink"].astype(int), blink_score(val["bs_left"], val["bs_right"]))

    results: dict[str, object] = {"threshold": threshold, "val": evaluate(val, threshold, fps)}
    big = val["eye_w_min"].astype(np.float64) >= min_eye_px
    results[f"val_eye{min_eye_px:g}px"] = evaluate(select(val, big), threshold, fps)
    if final:
        test = select(cols, split == "test")
        results["test"] = evaluate(test, threshold, fps)
        tbig = test["eye_w_min"].astype(np.float64) >= min_eye_px
        results[f"test_eye{min_eye_px:g}px"] = evaluate(select(test, tbig), threshold, fps)

    if save:
        log = RunLogger(
            run_id,
            config={"model": "mediapipe_blendshape_threshold", "score": "mean(eyeBlinkLeft, eyeBlinkRight)",
                    "threshold_from": "val best frame F1", "min_eye_px": min_eye_px, "final": final},
            data_version=f"MPEblink (Zenodo 7754768) status-0 rows, {scores.name}",
        )
        for group, res in results.items():
            if isinstance(res, dict):
                log.log_metrics(group, {"f1": res["frame"]["f1"], "pr_auc": res["pr_auc"], "event_f1": res["event"]["f1"]})
        log.add_note("threshold and the val numbers are chosen on the same split: val is optimistic")
        if not fps:
            log.add_note("no clip fps in the scores file: false alarms per minute not computed")
        log.save()
        print(log.to_markdown_row(keys=["val.f1", "val.pr_auc", "val.event_f1"] + (["test.f1", "test.pr_auc", "test.event_f1"] if final else [])))
    return results


def _print(results: Mapping[str, object]) -> None:
    print(f"threshold (from val): {results['threshold']:.3f}")
    print("| set | rows | blink % | frame P | frame R | frame F1 | PR-AUC | event F1 | false alarms/min |")
    print("|---|---|---|---|---|---|---|---|---|")
    for name, r in results.items():
        if not isinstance(r, dict):
            continue
        fa = r["event"].get("false_alarms_per_min")
        print(f"| {name} | {r['rows']:,} | {100 * r['blink_share']:.2f} | {r['frame']['precision']:.3f} | {r['frame']['recall']:.3f} | "
              f"{r['frame']['f1']:.3f} | {r['pr_auc']:.3f} | {r['event']['f1']:.3f} | {'n/a' if fa is None else f'{fa:.2f}'} |")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--scores", type=Path, required=True)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--final", action="store_true", help="also report MPEblink test (only for the final report)")
    ap.add_argument("--min-eye-px", type=float, default=20.0)
    ap.add_argument("--lag-scan", action="store_true", help="only print PR-AUC on val for frame shifts -6..+6 (alignment check)")
    a = ap.parse_args(argv)
    if a.lag_scan:
        cols, _ = load_scores(a.scores)
        val = select(cols, cols["split"].astype(str) == "val")
        print("| lag (frames) | val PR-AUC |\n|---|---|")
        for lag, ap_ in lag_scan(val).items():
            print(f"| {lag:+d} | {ap_:.3f} |")
        return
    _print(run(a.scores, a.run_id, a.final, a.min_eye_px))


if __name__ == "__main__":
    main()
