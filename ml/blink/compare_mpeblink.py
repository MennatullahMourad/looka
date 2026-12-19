"""Our blink CNN vs the MediaPipe blendshape baseline on the SAME MPEblink frames (PROJECT.md 2026-11-03).

Input: `cnn_scores_<run-id>.npz` made on Colab by ml/notebooks/mpeblink_cnn_scores_colab.py: one row
per (frame, person) where MediaPipe found the labelled face, with the MediaPipe blendshape scores
AND our CNN score. Both methods are judged on exactly these rows.

What is reported (val; test only with --final, for the report)
  * PR-AUC of each method (no threshold needed) and the difference CNN - MediaPipe with a 95 %
    bootstrap interval over CLIPS (frames of one clip are not independent, so clips are resampled);
  * frame P / R / F1 and event F1 / false alarms per minute at a threshold:
      - mediapipe     : threshold = best F1 on val (as mp-001),
      - cnn_rtbene_thr: the threshold chosen on RT-BENE fold 2 and stored in the checkpoint
                        -> how the model does on a NEW dataset with NO retuning (the honest transfer),
      - cnn_val_thr   : threshold = best F1 on MPEblink val (same advantage MediaPipe gets);
    thresholds tuned on val make the val numbers optimistic for both methods equally;
  * the same table for rows with the smaller eye box >= --min-eye-px (default 20 px).
Caveat to state: MPEblink = movie clips, adults, not phone selfies; RT-BENE-trained model, never
trained on MPEblink. Frames where MediaPipe found no face are not in this comparison.

Usage (from the repo root):
    python -m ml.blink.compare_mpeblink --scores ml/data/mpeblink/cnn_scores_blink-cnn-001.npz --run-id cmp-001
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Mapping

import numpy as np

from ml.blink import baseline_mediapipe as bm
from ml.common import metrics as m
from ml.common.runlog import RunLogger


def load(path: Path) -> tuple[dict[str, np.ndarray], dict[str, float], float]:
    cols, fps = bm.load_scores(path)
    with np.load(path, allow_pickle=False) as z:
        if "cnn_score" not in z:
            raise ValueError(f"{path} has no cnn_score column (is it the MediaPipe-only file?)")
        cols["cnn_score"] = z["cnn_score"].astype(np.float64)
        thr = float(z["rtbene_threshold"][0]) if "rtbene_threshold" in z else float("nan")
    if len(cols["cnn_score"]) != len(cols["blink"]):
        raise ValueError("cnn_score has a different length")
    if np.isnan(cols["cnn_score"]).any():
        raise ValueError("NaN in cnn_score")
    return cols, fps, thr


def at_threshold(cols: Mapping[str, np.ndarray], score: np.ndarray, thr: float, fps: Mapping[str, float]) -> dict:
    y = cols["blink"].astype(int)
    pred = (score >= thr).astype(int)
    return {"threshold": float(thr), "frame": m.frame_metrics(y, pred), "event": bm.event_counts(cols, pred, fps)}


def bootstrap_ap_diff(y: np.ndarray, s_a: np.ndarray, s_b: np.ndarray, clip: np.ndarray, n: int = 500, seed: int = 0):
    """95 % interval of AP(a) - AP(b), resampling whole clips with replacement."""
    rng = np.random.default_rng(seed)
    clips, inv = np.unique(clip, return_inverse=True)
    rows_of = [np.flatnonzero(inv == i) for i in range(len(clips))]
    diffs = []
    for _ in range(n):
        pick = rng.integers(0, len(clips), len(clips))
        idx = np.concatenate([rows_of[i] for i in pick])
        if y[idx].sum() == 0:
            continue
        diffs.append(m.average_precision(y[idx], s_a[idx]) - m.average_precision(y[idx], s_b[idx]))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return float(lo), float(hi), len(diffs)


def compare(cols: Mapping[str, np.ndarray], fps: Mapping[str, float], thr_mp: float, thr_cnn_val: float,
            thr_rtbene: float, n_boot: int) -> dict:
    y = cols["blink"].astype(int)
    s_mp = bm.blink_score(cols["bs_left"], cols["bs_right"])
    s_cnn = cols["cnn_score"]
    ap_mp, ap_cnn = m.average_precision(y, s_mp), m.average_precision(y, s_cnn)
    lo, hi, used = bootstrap_ap_diff(y, s_cnn, s_mp, cols["clip"].astype(str), n=n_boot) if n_boot else (float("nan"),) * 2 + (0,)
    out = {
        "rows": int(len(y)), "clips": int(len(np.unique(cols["clip"]))), "blink_share": float(y.mean()),
        "pr_auc": {"mediapipe": ap_mp, "cnn": ap_cnn, "diff_cnn_minus_mp": ap_cnn - ap_mp, "diff_ci95": [lo, hi], "bootstrap_n": used},
        "mediapipe": at_threshold(cols, s_mp, thr_mp, fps),
        "cnn_val_thr": at_threshold(cols, s_cnn, thr_cnn_val, fps),
    }
    if not np.isnan(thr_rtbene):
        out["cnn_rtbene_thr"] = at_threshold(cols, s_cnn, thr_rtbene, fps)
    return out


def run(scores: Path, run_id: str | None, final: bool, min_eye_px: float, n_boot: int = 500) -> dict:
    cols, fps, thr_rtbene = load(scores)
    split = cols["split"].astype(str)
    val = bm.select(cols, split == "val")
    if len(val["blink"]) == 0:
        raise ValueError("no val rows: thresholds must be chosen on val")
    y_val = val["blink"].astype(int)
    thr_mp, _ = m.best_f1_threshold(y_val, bm.blink_score(val["bs_left"], val["bs_right"]))
    thr_cnn, _ = m.best_f1_threshold(y_val, val["cnn_score"])

    results: dict[str, object] = {"thresholds": {"mediapipe_val": thr_mp, "cnn_val": thr_cnn, "cnn_rtbene": thr_rtbene}}
    sets = [("val", val)]
    if final:
        test = bm.select(cols, split == "test")
        if len(test["blink"]) == 0:
            raise ValueError("--final but the scores file has no test rows (score test on Colab first)")
        sets.append(("test", test))
    for name, part in sets:
        results[name] = compare(part, fps, thr_mp, thr_cnn, thr_rtbene, n_boot)
        big = part["eye_w_min"].astype(np.float64) >= min_eye_px
        results[f"{name}_eye{min_eye_px:g}px"] = compare(bm.select(part, big), fps, thr_mp, thr_cnn, thr_rtbene, n_boot)

    if run_id:
        log = RunLogger(run_id, config={"script": "ml/blink/compare_mpeblink.py", "scores": scores.name, "final": final,
                                        "min_eye_px": min_eye_px, "bootstrap": f"{n_boot} clip resamples"},
                        data_version=f"MPEblink (Zenodo 7754768) status-0 rows, {scores.name}")
        for name, r in results.items():
            if name == "thresholds":
                log.log_metrics(name, r)
                continue
            log.log_metrics(name, {"pr_auc_mp": r["pr_auc"]["mediapipe"], "pr_auc_cnn": r["pr_auc"]["cnn"],
                                   "diff_ci95": r["pr_auc"]["diff_ci95"],
                                   "f1_mp": r["mediapipe"]["frame"]["f1"], "f1_cnn_val_thr": r["cnn_val_thr"]["frame"]["f1"],
                                   "f1_cnn_rtbene_thr": r.get("cnn_rtbene_thr", {}).get("frame", {}).get("f1")})
        log.add_note("thresholds chosen on MPEblink val (except cnn_rtbene_thr): val numbers optimistic for both methods")
        log.save()
        print(log.to_markdown_row(keys=["val.pr_auc_mp", "val.pr_auc_cnn", "val.f1_mp", "val.f1_cnn_val_thr", "val.f1_cnn_rtbene_thr"]))
    return results


def _fmt_fa(r: Mapping) -> str:
    fa = r["event"].get("false_alarms_per_min")
    return "n/a" if fa is None else f"{fa:.2f}"


def _print(results: Mapping[str, object]) -> None:
    t = results["thresholds"]
    print(f"thresholds: mediapipe (val) {t['mediapipe_val']:.3f} | cnn (val) {t['cnn_val']:.4f} | cnn (RT-BENE) {t['cnn_rtbene']:.4f}")
    for name, r in results.items():
        if name == "thresholds":
            continue
        p = r["pr_auc"]
        print(f"\n## {name}: {r['rows']:,} rows, {r['clips']} clips, blink {100 * r['blink_share']:.2f} %")
        print(f"PR-AUC  mediapipe {p['mediapipe']:.3f} | cnn {p['cnn']:.3f} | cnn - mediapipe {p['diff_cnn_minus_mp']:+.3f} "
              f"(95 % CI over clips {p['diff_ci95'][0]:+.3f} .. {p['diff_ci95'][1]:+.3f}, n={p['bootstrap_n']})")
        print("| method | threshold | frame P | frame R | frame F1 | event F1 | false alarms/min |")
        print("|---|---|---|---|---|---|---|")
        for key in ("mediapipe", "cnn_rtbene_thr", "cnn_val_thr"):
            if key in r:
                x = r[key]
                print(f"| {key} | {x['threshold']:.4f} | {x['frame']['precision']:.3f} | {x['frame']['recall']:.3f} | "
                      f"{x['frame']['f1']:.3f} | {x['event']['f1']:.3f} | {_fmt_fa(x)} |")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--scores", type=Path, required=True)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--final", action="store_true", help="also report MPEblink test (final report only)")
    ap.add_argument("--min-eye-px", type=float, default=20.0)
    ap.add_argument("--bootstrap", type=int, default=500)
    a = ap.parse_args(argv)
    _print(run(a.scores, a.run_id, a.final, a.min_eye_px, a.bootstrap))


if __name__ == "__main__":
    main()
