"""FAIR MediaPipe baseline for mpb-cnn-k5-001: the same 5-frame window and the same training data.

Why: mp-001 is MediaPipe's blendshape score on ONE frame with one threshold and no training on
MPEblink, while mpb-cnn-k5-001 sees 5 frames and was trained on MPEblink train. A difference could
come from "temporal + trained", not from the CNN. This baseline gives MediaPipe the same advantages:
  * features = eyeBlinkLeft / eyeBlinkRight of the k frames around the row (same windows as the CNN:
    ml/blink/mpeblink_data.neighbor_index, never across a gap or another person),
  * the same scores minus the median of that person's mean score in the clip (a personal baseline -
    the app also compares the child with her own baseline). The median uses the whole clip, no labels.
  * class-balanced L2 logistic regression trained on MPEblink train (ml/blink/baseline_pixels.fit_logreg),
    L2 and threshold chosen on val (same optimism as the CNN). Test is never read.
Then it compares with the CNN on the SAME val rows: PR-AUC with a 95 % clip-bootstrap interval.

Usage on Colab (code zip as for train_mpeblink):
    main(["--frames", ".../mpeblink_processed/frames", "--cnn-scores", ".../models/cnn_scores_mpb-cnn-k5-001.npz",
          "--run-id", "mp-temporal-001"])
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

import numpy as np

from ml.blink import compare_mpeblink as cmp
from ml.blink import mpeblink_data as md
from ml.blink.baseline_pixels import fit_logreg, predict_score
from ml.common import metrics as m
from ml.common.runlog import RunLogger

L2_GRID = (1e-4, 1e-3, 1e-2, 1e-1)


def person_median(rows: dict[str, np.ndarray]) -> np.ndarray:
    """Per row: median of the mean blendshape score over all rows of the same (clip, person)."""
    mean = (rows["bs_left"].astype(np.float64) + rows["bs_right"].astype(np.float64)) / 2
    key = np.char.add(rows["clip"].astype(str), np.char.add("#", rows["person"].astype(str)))
    _, inv = np.unique(key, return_inverse=True)
    order = np.argsort(inv, kind="stable")  # one pass over groups instead of one mask per group
    bounds = np.flatnonzero(np.diff(inv[order])) + 1
    med = np.array([np.median(mean[g]) for g in np.split(order, bounds)]) if len(inv) else np.zeros(0)
    return med[inv]


def features(rows: dict[str, np.ndarray], k: int) -> np.ndarray:
    """(N, 4k): left/right scores of the k window frames, raw and minus the person median."""
    nbr = md.neighbor_index(rows, k)
    left = rows["bs_left"].astype(np.float64)[nbr]
    right = rows["bs_right"].astype(np.float64)[nbr]
    med = person_median(rows)[:, None]
    x = np.concatenate([left, right, left - med, right - med], axis=1)
    if np.isnan(x).any():
        raise ValueError("NaN blendshape score on a status-0 row")
    return x


def fit_and_score(tr: dict, va: dict, k: int, l2_grid=L2_GRID) -> tuple[np.ndarray, dict]:
    x_tr, x_va = features(tr, k), features(va, k)
    mu, sd = x_tr.mean(axis=0), x_tr.std(axis=0)
    sd[sd < 1e-9] = 1.0
    x_tr, x_va = (x_tr - mu) / sd, (x_va - mu) / sd
    y_tr, y_va = tr["blink"].astype(int), va["blink"].astype(int)
    best = None
    for l2 in l2_grid:
        w, b = fit_logreg(x_tr, y_tr, l2=l2)
        s = predict_score(x_va, w, b)
        ap = m.average_precision(y_va, s)
        if best is None or ap > best[0]:
            best = (ap, l2, s)
    return best[2], {"l2": best[1], "val_pr_auc": best[0]}


def main(argv: Sequence[str] | None = None) -> dict:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--frames", type=Path, required=True)
    p.add_argument("--cnn-scores", type=Path, required=True, help="cnn_scores_<run>.npz of the model to compare")
    p.add_argument("--run-id", required=True)
    p.add_argument("--temporal", type=int, default=5)
    p.add_argument("--max-clips", type=int, default=None)
    p.add_argument("--runs-dir", type=Path, default=None)
    p.add_argument("--commit", default=None)
    p.add_argument("--bootstrap", type=int, default=500)
    a = p.parse_args(argv)

    tr = md.load_split(a.frames, "train", max_clips=a.max_clips, patches=False)
    va = md.load_split(a.frames, "val", max_clips=a.max_clips, patches=False)
    print(f"train {len(tr['blink']):,} rows, val {len(va['blink']):,} rows")
    score, info = fit_and_score(tr, va, a.temporal)

    cols, fps, _ = cmp.load(a.cnn_scores)
    for key in ("clip", "person", "frame", "blink"):  # the CNN file must have exactly these rows, same order
        if not np.array_equal(np.asarray(cols[key]).astype(str), np.asarray(va[key]).astype(str)):
            raise ValueError(f"{a.cnn_scores.name}: rows differ from the val rows here ({key}) - not the same frames")
    y = va["blink"].astype(int)
    s_cnn = cols["cnn_score"]
    thr_mpt, _ = m.best_f1_threshold(y, score)
    thr_cnn, _ = m.best_f1_threshold(y, s_cnn)
    lo, hi, n = cmp.bootstrap_ap_diff(y, s_cnn, score, va["clip"].astype(str), n=a.bootstrap)
    res = {
        "mp_temporal": {"pr_auc": m.average_precision(y, score), **info, **cmp.at_threshold(cols, score, thr_mpt, fps)},
        "cnn": {"pr_auc": m.average_precision(y, s_cnn), **cmp.at_threshold(cols, s_cnn, thr_cnn, fps)},
        "diff_cnn_minus_mp_temporal": {"pr_auc": m.average_precision(y, s_cnn) - m.average_precision(y, score), "ci95": [lo, hi], "n": n},
    }
    print(f"\nMPEblink val, {len(y):,} rows, k={a.temporal}")
    print("| method | PR-AUC | threshold | frame P | frame R | frame F1 | event F1 | false alarms/min |")
    print("|---|---|---|---|---|---|---|---|")
    for name in ("mp_temporal", "cnn"):
        r = res[name]
        fa = r["event"].get("false_alarms_per_min")
        print(f"| {name} | {r['pr_auc']:.3f} | {r['threshold']:.3f} | {r['frame']['precision']:.3f} | {r['frame']['recall']:.3f} | "
              f"{r['frame']['f1']:.3f} | {r['event']['f1']:.3f} | {'n/a' if fa is None else f'{fa:.2f}'} |")
    d = res["diff_cnn_minus_mp_temporal"]
    print(f"PR-AUC cnn - mp_temporal {d['pr_auc']:+.3f} (95 % CI over clips {lo:+.3f} .. {hi:+.3f}, n={n}); "
          f"mp_temporal L2 {info['l2']:g}. For reference: single-frame MediaPipe mp-001 PR-AUC 0.091.")

    log = RunLogger(a.run_id, runs_dir=a.runs_dir, commit=a.commit,
                    config={"script": "ml/blink/baseline_mediapipe_temporal.py", "temporal_k": a.temporal, "l2": info["l2"],
                            "features": "bs left/right of k frames, raw + minus person median; logistic", "cnn_scores": a.cnn_scores.name,
                            "max_clips": a.max_clips},
                    data_version="MPEblink (Zenodo 7754768) status-0 rows, train / val official splits")
    log.log_metrics("val", {"pr_auc_mp_temporal": res["mp_temporal"]["pr_auc"], "pr_auc_cnn": res["cnn"]["pr_auc"],
                            "f1_mp_temporal": res["mp_temporal"]["frame"]["f1"], "event_f1_mp_temporal": res["mp_temporal"]["event"]["f1"],
                            "diff_ci95": [lo, hi]})
    log.add_note("L2 and thresholds chosen on val (optimistic for both); test not read; actor overlap not verified")
    if a.max_clips:
        log.add_note(f"SMOKE RUN ({a.max_clips} clips per split)")
    log.save()
    print(log.to_markdown_row(keys=["val.pr_auc_mp_temporal", "val.pr_auc_cnn", "val.f1_mp_temporal", "val.event_f1_mp_temporal"]))
    return res


if __name__ == "__main__":
    main()
