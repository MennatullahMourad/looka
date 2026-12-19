"""Reference baselines for RT-BENE eye patches (no face needed, no MediaPipe).

Why this exists: the MediaPipe blendshape baseline needs a full face, and our RT-BENE copy holds
only 60x36 eye patches. So on RT-BENE every model is compared with the baselines below; the
MediaPipe baseline is compared on MPEblink test frames, where full faces exist (PROJECT.md,
decision 2026-11-03).

Baselines (all evaluated on fold 2 = validation, frame level, label 0.5 dropped)
  always_open   predicts "open" for every frame            -> F1 = 0 (floor)
  always_blink  predicts "blink" for every frame           -> F1 = 2p / (1 + p) with p = blink share
  pixel_lr      logistic regression on the two 30x18 gray patches (per-patch z-score, class-balanced
                weights, L2 chosen on fold 2 from a small grid), decision threshold = best F1 on fold 2
A CNN that cannot clearly beat pixel_lr is not worth its size.

Protocol (PROJECT.md 2026-10-23): train on folds 0+1, validate on fold 2. **Fold 3 (test) is never
read by this script** (ml.common.rt_bene refuses it). The L2 value and the threshold are both
chosen on fold 2, so the fold-2 numbers are slightly optimistic; the final numbers on fold 3 come
later, from a retrain on folds 0+1+2.

Usage (from the repo root):
    python -m ml.blink.baseline_pixels --max-subjects-per-fold 1 --run-id smoke-001   # quick check
    python -m ml.blink.baseline_pixels --run-id blink-001                              # full run
It prints a table, writes ml/runs/<run-id>.json (gitignored) and prints one row for the
Experiment log in PROJECT.md. Run IDs are unique: a second run needs a new --run-id.
"""
from __future__ import annotations

import argparse
import hashlib
import time
from pathlib import Path
from typing import Sequence

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from ml.common import metrics as m
from ml.common import rt_bene
from ml.common.runlog import RunLogger

TRAIN_FOLDS = (0, 1)
VAL_FOLDS = (2,)
DEFAULT_L2_GRID = (1e-4, 1e-3, 1e-2)


# ------------------------------------------------------------------ features
def patch_features(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """(N,H,W) uint8 left/right patches -> (N, 2*H*W) float32.

    Each patch is z-scored on its own (mean 0, std 1) so that brightness and contrast of a
    subject or a camera do not decide the result; a constant patch becomes all zeros.
    """

    def z(a: np.ndarray) -> np.ndarray:
        a = a.reshape(a.shape[0], -1).astype(np.float32)
        mu = a.mean(axis=1, keepdims=True)
        sd = a.std(axis=1, keepdims=True)
        return (a - mu) / np.maximum(sd, 1e-3)

    return np.concatenate([z(left), z(right)], axis=1)


# ---------------------------------------------------------- logistic regression
def logreg_objective(X: np.ndarray, y: np.ndarray, l2: float):
    """Returns f(theta) -> (loss, gradient) for theta = [weights..., bias].

    loss = weighted mean log-loss + 0.5 * l2 * ||w||^2, with weights n / (2 * n_class) so that
    both classes count the same although blinks are ~4 % of the frames.
    """
    y = np.asarray(y)
    if set(np.unique(y).tolist()) != {0, 1}:
        raise ValueError("fit_logreg needs both classes (0 and 1) in y")
    n, d = X.shape
    yf = y.astype(np.float64)
    n_pos = yf.sum()
    sw = np.where(y == 1, n / (2 * n_pos), n / (2 * (n - n_pos)))
    total = sw.sum()

    def objective(theta: np.ndarray):
        w = theta[:d].astype(X.dtype, copy=False)
        z = (X @ w).astype(np.float64) + theta[d]
        loss = float(np.sum(sw * (np.logaddexp(0.0, z) - yf * z)) / total + 0.5 * l2 * theta[:d] @ theta[:d])
        r = sw * (expit(z) - yf) / total
        grad_w = (X.T @ r.astype(X.dtype)).astype(np.float64) + l2 * theta[:d]
        return loss, np.concatenate([grad_w, [r.sum()]])

    return objective


def fit_logreg(X: np.ndarray, y: np.ndarray, *, l2: float, max_iter: int = 200) -> tuple[np.ndarray, float]:
    """Class-balanced, L2-regularised logistic regression (L-BFGS). Returns (weights, bias)."""
    objective = logreg_objective(X, y, l2)
    res = minimize(objective, np.zeros(X.shape[1] + 1), jac=True, method="L-BFGS-B", options={"maxiter": max_iter})
    return res.x[:-1].astype(X.dtype), float(res.x[-1])


def predict_score(X: np.ndarray, w: np.ndarray, b: float) -> np.ndarray:
    """Blink probability per frame."""
    return expit((X @ w).astype(np.float64) + b)


# ----------------------------------------------------------------- evaluation
def _summary(y: np.ndarray, pred: np.ndarray, ap: float, threshold: float | None) -> dict:
    f = m.frame_metrics(y, pred)
    out = {"f1": f["f1"], "precision": f["precision"], "recall": f["recall"], "pr_auc": ap}
    if threshold is not None:
        out["threshold"] = threshold
    return out


def evaluate_baselines(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    subject_va: np.ndarray,
    *,
    l2_grid: Sequence[float] = DEFAULT_L2_GRID,
    max_iter: int = 200,
) -> dict:
    """Fit pixel_lr on the training part and score all three baselines on the validation part."""
    prevalence = float(y_va.mean())
    results: dict = {
        # a constant score has PR-AUC = prevalence, whatever the threshold
        "always_open": _summary(y_va, np.zeros_like(y_va), prevalence, None),
        "always_blink": _summary(y_va, np.ones_like(y_va), prevalence, None),
    }

    fits = []
    for l2 in l2_grid:
        w, b = fit_logreg(X_tr, y_tr, l2=l2, max_iter=max_iter)
        score = predict_score(X_va, w, b)
        fits.append((m.average_precision(y_va, score), l2, score))
    ap, l2, score = max(fits, key=lambda t: t[0])
    threshold, _ = m.best_f1_threshold(y_va, score)
    pred = (score >= threshold).astype(np.int8)
    results["pixel_lr"] = {
        **_summary(y_va, pred, ap, threshold),
        "l2": l2,
        "l2_grid_pr_auc": {str(g_l2): g_ap for g_ap, g_l2, _ in fits},
    }
    results["pixel_lr_per_subject_f1"] = {
        sid: m.frame_metrics(y_va[subject_va == sid], pred[subject_va == sid])["f1"]
        for sid in sorted(set(subject_va.tolist()))
    }
    return results


# ------------------------------------------------------------------------ main
def _data_version(data_dir: Path) -> str:
    sha = hashlib.sha256((data_dir / "rt_bene_subjects.csv").read_bytes()).hexdigest()[:12]
    return f"RT-BENE (Zenodo 3685316) noglasses_eyes, official folds, label 0.5 dropped, rt_bene_subjects.csv sha256 {sha}"


def main(argv: Sequence[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=rt_bene.DEFAULT_DATA)
    parser.add_argument("--run-id", default="blink-001")
    parser.add_argument("--runs-dir", type=Path, default=None, help="default: ml/runs (gitignored)")
    parser.add_argument("--l2", type=float, nargs="+", default=list(DEFAULT_L2_GRID))
    parser.add_argument("--max-iter", type=int, default=200)
    parser.add_argument("--max-subjects-per-fold", type=int, default=None, help="quick smoke run on fewer subjects")
    args = parser.parse_args(argv)

    run = RunLogger(args.run_id, runs_dir=args.runs_dir, data_version=_data_version(args.data))
    if run.path.exists():  # fail now, not after minutes of training
        raise FileExistsError(f"{run.path} already exists - choose a new --run-id")

    t0 = time.time()
    print(f"loading folds {TRAIN_FOLDS} (train) and {VAL_FOLDS} (validation) from {args.data} ...")
    train = rt_bene.load_patches(args.data, TRAIN_FOLDS, max_subjects_per_fold=args.max_subjects_per_fold)
    val = rt_bene.load_patches(args.data, VAL_FOLDS, max_subjects_per_fold=args.max_subjects_per_fold)
    print(f"  train {train.n} frames ({100 * train.y.mean():.2f} % blink), "
          f"validation {val.n} frames ({100 * val.y.mean():.2f} % blink), {time.time() - t0:.0f} s")

    X_tr, X_va = patch_features(train.left, train.right), patch_features(val.left, val.right)
    res = evaluate_baselines(X_tr, train.y, X_va, val.y, val.subject, l2_grid=args.l2, max_iter=args.max_iter)

    print("\nfold 2 (validation), frame level:")
    print(f"{'baseline':14s} {'F1':>6s} {'precision':>10s} {'recall':>7s} {'PR-AUC':>7s}")
    for name in ("always_open", "always_blink", "pixel_lr"):
        r = res[name]
        print(f"{name:14s} {r['f1']:6.3f} {r['precision']:10.3f} {r['recall']:7.3f} {r['pr_auc']:7.3f}")
    print("pixel_lr F1 per validation subject: "
          + ", ".join(f"{sid} {f:.3f}" for sid, f in res["pixel_lr_per_subject_f1"].items()))

    run.config.update({
        "script": "ml/blink/baseline_pixels.py",
        "baselines": "always_open, always_blink, pixel_lr",
        "patch_size": "30x18 gray, left+right, per-patch z-score",
        "train_folds": list(TRAIN_FOLDS),
        "val_folds": list(VAL_FOLDS),
        "l2_grid": list(args.l2),
        "l2_chosen": res["pixel_lr"]["l2"],
        "max_iter": args.max_iter,
        "max_subjects_per_fold": args.max_subjects_per_fold,
        "train_frames": train.n,
        "val_frames": val.n,
    })
    run.log_metrics("val", {name: res[name] for name in ("always_open", "always_blink", "pixel_lr")})
    run.log_metrics("val_per_subject_f1", res["pixel_lr_per_subject_f1"])
    note = "frame level; L2 and threshold chosen on fold 2 (optimistic); fold 3 not read"
    if args.max_subjects_per_fold:
        note = f"SMOKE RUN ({args.max_subjects_per_fold} subject(s) per fold) - " + note
    run.add_note(note)
    path = run.save()
    print(f"\nsaved {path}")
    print("row for PROJECT.md -> Experiment log:")
    print(run.to_markdown_row(
        keys=["val.pixel_lr.f1", "val.pixel_lr.pr_auc", "val.always_blink.f1", "val.always_blink.pr_auc"],
        config_keys=["baselines", "patch_size", "train_folds", "val_folds", "l2_chosen"],
    ))
    return res


if __name__ == "__main__":
    main()
