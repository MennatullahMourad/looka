"""T3: temperature-scaling calibration + an abstain ("not sure") band for the blink score.

Why: the app turns the blink score into decisions and into the parent-facing confidence (CONTRACT §5.1).
A raw CNN score of 0.9 does not mean "90 % sure": small CNNs are over- or under-confident. Temperature
scaling (Guo et al. 2017) fixes that with ONE number T: p = sigmoid(logit / T). It does not change the
ranking, so PR-AUC stays the same; only the meaning of the number changes. Frames whose calibrated p is
inside [lo, hi] are "not sure"; they are not counted either way, and their share per minute feeds the
"مش متأكدة" chip.

Honest protocol: the val clips are cut into two halves by clip. T and the band are fitted on half A; ECE,
error and coverage are reported on half B (and the other way round). The numbers are therefore not tuned
on the rows that report them. MPEblink test stays unread.

Input: a scores file from train_mpeblink.py / distill_mpeblink.py (cnn_scores_<run>.npz: cnn_score =
debiased probability, blink, clip).

Usage:
    python -m ml.blink.calibrate --scores .../cnn_scores_mpb-cnn-k5-001.npz --max-error 0.05
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

import numpy as np

EPS = 1e-6


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


def nll(z: np.ndarray, y: np.ndarray, temp: float) -> float:
    p = np.clip(sigmoid(z / temp), EPS, 1 - EPS)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def fit_temperature(z: np.ndarray, y: np.ndarray, lo: float = 0.05, hi: float = 20.0) -> float:
    """T minimising the NLL: golden-section search on log T (the NLL is unimodal in T for a fixed sign)."""
    a, b = np.log(lo), np.log(hi)
    g = (np.sqrt(5) - 1) / 2
    c, d = b - g * (b - a), a + g * (b - a)
    for _ in range(80):
        if nll(z, y, np.exp(c)) < nll(z, y, np.exp(d)):
            b = d
        else:
            a = c
        c, d = b - g * (b - a), a + g * (b - a)
    return float(np.exp((a + b) / 2))


def ece(p: np.ndarray, y: np.ndarray, bins: int = 15) -> float:
    """Expected calibration error: mean |accuracy - confidence| over equal-width bins of p, weighted by size."""
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    total = 0.0
    for b in range(bins):
        sel = idx == b
        if sel.any():
            total += sel.mean() * abs(y[sel].mean() - p[sel].mean())
    return float(total)


def band_for(p: np.ndarray, y: np.ndarray, threshold: float, max_error: float) -> tuple[float, float]:
    """The narrowest band [lo, hi] around `threshold` whose outside frames have error rate <= max_error.
    Widens symmetrically in probability-rank steps; returns (threshold, threshold) if already good enough."""
    def err(lo: float, hi: float) -> tuple[float, float]:
        out = (p < lo) | (p > hi)
        if not out.any():
            return 0.0, 0.0
        pred = p[out] > threshold
        return float((pred != (y[out] == 1)).mean()), float(out.mean())

    if err(threshold, threshold)[0] <= max_error:
        return threshold, threshold
    for w in np.linspace(0.01, 0.5, 50):
        lo, hi = max(0.0, threshold - w), min(1.0, threshold + w)
        if err(lo, hi)[0] <= max_error:
            return float(lo), float(hi)
    return 0.0, 1.0


def evaluate(p: np.ndarray, y: np.ndarray, threshold: float, band: tuple[float, float]) -> dict:
    lo, hi = band
    out = (p < lo) | (p > hi)
    pred = p > threshold
    return {
        "ece": ece(p, y),
        "nll": float(-np.mean(y * np.log(np.clip(p, EPS, 1)) + (1 - y) * np.log(np.clip(1 - p, EPS, 1)))),
        "coverage": float(out.mean()),  # share of frames decided (not "not sure")
        "error_decided": float((pred[out] != (y[out] == 1)).mean()) if out.any() else 0.0,
        "error_all": float((pred != (y == 1)).mean()),
    }


def split_by_clip(clip: np.ndarray, seed: int = 0) -> np.ndarray:
    """Boolean mask: True = half A (about half of the clips, chosen at random with `seed`)."""
    names = np.unique(clip)
    rng = np.random.default_rng(seed)
    a = set(rng.permutation(names)[: len(names) // 2].tolist())
    return np.array([c in a for c in clip])


def two_fold(p_raw: np.ndarray, y: np.ndarray, clip: np.ndarray, max_error: float, threshold_raw: float, seed: int = 0) -> dict:
    """Fit on one half of the clips, report on the other, both ways; returns per-direction results + T."""
    z = logit(p_raw)
    mask = split_by_clip(clip, seed)
    out = {}
    for name, fit_m, test_m in (("A->B", mask, ~mask), ("B->A", ~mask, mask)):
        temp = fit_temperature(z[fit_m], y[fit_m])
        thr = float(sigmoid(logit(np.array([threshold_raw]))[0] / temp))  # the same decision, on the new scale
        p_fit, p_test = sigmoid(z[fit_m] / temp), sigmoid(z[test_m] / temp)
        band = band_for(p_fit, y[fit_m], thr, max_error)
        out[name] = {
            "temperature": temp,
            "threshold": thr,
            "band": band,
            "raw": evaluate(p_raw[test_m], y[test_m], threshold_raw, (threshold_raw, threshold_raw)),
            "calibrated": evaluate(p_test, y[test_m], thr, band),
        }
    return out


def main(argv: Sequence[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--scores", type=Path, required=True)
    ap.add_argument("--threshold", type=float, default=None, help="raw decision threshold (default: best-F1 on val)")
    ap.add_argument("--max-error", type=float, default=0.05, help="error allowed on the decided frames")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    with np.load(a.scores, allow_pickle=False) as z:
        p, y, clip = z["cnn_score"].astype(np.float64), z["blink"].astype(int), z["clip"]
    thr = a.threshold
    if thr is None:
        from ml.common import metrics as m

        thr, _ = m.best_f1_threshold(y, p)
    res = two_fold(p, y, clip, a.max_error, float(thr), a.seed)
    for k, r in res.items():
        print(f"\n{k}: T = {r['temperature']:.3f}, threshold {r['threshold']:.3f}, not-sure band {r['band'][0]:.3f}..{r['band'][1]:.3f}")
        for which in ("raw", "calibrated"):
            e = r[which]
            print(f"  {which:10s} ECE {e['ece']:.4f}  NLL {e['nll']:.4f}  decided {100 * e['coverage']:.1f} %  "
                  f"error on decided {100 * e['error_decided']:.2f} %  (all {100 * e['error_all']:.2f} %)")
    return res


if __name__ == "__main__":
    main()
