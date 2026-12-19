"""Blink metrics shared by every model and by the MediaPipe baseline (numpy only).

Why these metrics: RT-BENE has about 1 blink frame per 22.6 open frames (DATASETS.md),
so accuracy is useless. We report
  * precision / recall / F1 of the blink class (frame level),
  * PR-AUC = average precision, for models that output a score,
  * EVENT metrics (a blink = a run of consecutive blink frames) and false alarms per
    minute, because the app raises alerts about events, not per-frame labels.

Conventions
  * labels and predictions: 1 = blink, 0 = open. Drop label 0.5 (uncertain) BEFORE calling;
    anything that is not 0 or 1 raises an error on purpose.
  * an event is (start, stop) with `stop` exclusive: frames start .. stop-1. MPEblink
    annotations (start / end frame) can be converted and passed in directly.
  * the decision threshold is chosen on validation data only (RT-BENE fold 2) with
    `best_f1_threshold`, then applied unchanged to the test fold.
  * frames are assumed to come at a fixed fps. A timestamp-aware version belongs to the
    thinning-curve task, not here.
  * when a metric has no data to work on (e.g. no predictions at all) precision / recall / F1
    are 0.0, never NaN, and the raw counts (tp, fp, fn) are returned next to them.

Example
    from ml.common import metrics as m
    thr, val_f1 = m.best_f1_threshold(y_val, score_val)           # on validation
    pred = (score_test >= thr).astype(int)
    m.sequence_event_metrics(y_test, pred, fps=30, merge_gap=1)   # one subject
"""
from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np

Event = tuple[int, int]  # (start, stop): frames start .. stop-1


# ------------------------------------------------------------- input checks
def _as_binary(values, name: str) -> np.ndarray:
    arr = np.asarray(values)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1-D, got shape {arr.shape}")
    if arr.dtype == bool:
        return arr.astype(np.int8)
    ok = np.isin(arr, (0, 1))
    if not ok.all():
        bad = np.unique(arr[~ok])[:5].tolist()
        raise ValueError(
            f"{name} must contain only 0 and 1 (found {bad}); drop label 0.5 before calling"
        )
    return arr.astype(np.int8)


def _pair(y_true, y_pred) -> tuple[np.ndarray, np.ndarray]:
    t = _as_binary(y_true, "y_true")
    p = _as_binary(y_pred, "y_pred")
    if t.shape != p.shape:
        raise ValueError(f"y_true and y_pred differ in length: {t.shape[0]} vs {p.shape[0]}")
    return t, p


# --------------------------------------------------------------- frame level
def precision_recall_f1(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    """Precision, recall, F1 from counts. Undefined cases return 0.0 (see module docstring)."""
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    return float(precision), float(recall), float(f1)


def confusion(y_true, y_pred) -> dict[str, int]:
    t, p = _pair(y_true, y_pred)
    return {
        "tp": int(np.sum((t == 1) & (p == 1))),
        "fp": int(np.sum((t == 0) & (p == 1))),
        "fn": int(np.sum((t == 1) & (p == 0))),
        "tn": int(np.sum((t == 0) & (p == 0))),
    }


def frame_metrics(y_true, y_pred) -> dict[str, float]:
    """Frame-level counts + precision / recall / F1 of the blink class."""
    c = confusion(y_true, y_pred)
    precision, recall, f1 = precision_recall_f1(c["tp"], c["fp"], c["fn"])
    return {
        **c,
        "n": c["tp"] + c["fp"] + c["fn"] + c["tn"],
        "positives": c["tp"] + c["fn"],
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


# ------------------------------------------------------------ score based
def _cumulative_counts(y_true, scores) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """tp / fp when predicting 1 for `score >= t`, for every distinct score t (descending).

    Equal scores are grouped, so the result does not depend on the order of the input.
    """
    t = _as_binary(y_true, "y_true")
    s = np.asarray(scores, dtype=np.float64)
    if s.shape != t.shape:
        raise ValueError(f"y_true and scores differ in length: {t.shape[0]} vs {s.shape[0]}")
    if t.size == 0:
        raise ValueError("empty input")
    if np.isnan(s).any():
        raise ValueError("scores contain NaN")
    order = np.argsort(-s, kind="mergesort")
    s_sorted, t_sorted = s[order], t[order]
    tps = np.cumsum(t_sorted)
    fps = np.cumsum(1 - t_sorted)
    last_of_group = np.r_[np.flatnonzero(np.diff(s_sorted)), s_sorted.size - 1]
    return tps[last_of_group], fps[last_of_group], s_sorted[last_of_group]


def average_precision(y_true, scores) -> float:
    """PR-AUC as sum over thresholds of (R_k - R_k-1) * P_k (the usual 'average precision')."""
    tps, fps, _ = _cumulative_counts(y_true, scores)
    positives = int(tps[-1])
    if positives == 0:
        raise ValueError("average_precision needs at least one positive (blink) label")
    precision = tps / (tps + fps)
    recall = tps / positives
    recall_prev = np.r_[0.0, recall[:-1]]
    return float(np.sum((recall - recall_prev) * precision))


def best_f1_threshold(y_true, scores) -> tuple[float, float]:
    """Threshold t (predict 1 when score >= t) with the best frame-level F1, and that F1.

    Use it on VALIDATION data only. If several thresholds tie, the highest one is returned
    (fewest false alarms).
    """
    tps, fps, thresholds = _cumulative_counts(y_true, scores)
    positives = int(tps[-1])
    if positives == 0:
        raise ValueError("best_f1_threshold needs at least one positive (blink) label")
    fns = positives - tps
    f1 = 2 * tps / (2 * tps + fps + fns)
    best = f1.max()
    idx = int(np.flatnonzero(f1 == best)[0])  # thresholds are descending: first = highest
    return float(thresholds[idx]), float(best)


# -------------------------------------------------------------- event level
def events_from_frames(y, *, min_len: int = 1, merge_gap: int = 0) -> list[Event]:
    """Runs of consecutive 1s as (start, stop) events, stop exclusive.

    merge_gap: runs separated by at most this many 0 frames are joined (a flickering
               prediction should not count as many blinks).
    min_len:   events shorter than this many frames are dropped AFTER merging.
    """
    if min_len < 1:
        raise ValueError("min_len must be >= 1")
    if merge_gap < 0:
        raise ValueError("merge_gap must be >= 0")
    arr = _as_binary(y, "y")
    edges = np.diff(np.r_[0, arr, 0])
    runs = list(zip(np.flatnonzero(edges == 1).tolist(), np.flatnonzero(edges == -1).tolist()))
    merged: list[Event] = []
    for start, stop in runs:
        if merged and start - merged[-1][1] <= merge_gap:
            merged[-1] = (merged[-1][0], stop)
        else:
            merged.append((start, stop))
    return [(s, e) for s, e in merged if e - s >= min_len]


def _check_event(event: Event) -> None:
    if event[1] <= event[0]:
        raise ValueError(f"bad event {event}: stop must be greater than start")


def temporal_iou(a: Event, b: Event) -> float:
    """Intersection over union of two (start, stop) intervals; 0.0 when they do not overlap."""
    _check_event(a)
    _check_event(b)
    inter = max(0, min(a[1], b[1]) - max(a[0], b[0]))
    union = (a[1] - a[0]) + (b[1] - b[0]) - inter
    return inter / union


def match_events(
    true_events: Sequence[Event], pred_events: Sequence[Event], iou_thr: float = 0.5
) -> list[tuple[int, int]]:
    """One-to-one matching of predicted to true events: best IoU first, IoU >= iou_thr.

    Returns sorted (true_index, pred_index) pairs. A prediction that overlaps two true events
    is matched to the better one only; the other prediction (if any) stays unmatched.
    """
    if not 0 < iou_thr <= 1:
        raise ValueError("iou_thr must be in (0, 1]")
    candidates = []
    for ti, t in enumerate(true_events):
        for pi, p in enumerate(pred_events):
            iou = temporal_iou(t, p)
            if iou >= iou_thr:
                candidates.append((-iou, ti, pi))
    candidates.sort()  # best IoU first, ties by index -> deterministic
    used_t: set[int] = set()
    used_p: set[int] = set()
    matches = []
    for _, ti, pi in candidates:
        if ti in used_t or pi in used_p:
            continue
        used_t.add(ti)
        used_p.add(pi)
        matches.append((ti, pi))
    return sorted(matches)


def event_metrics(
    true_events: Sequence[Event],
    pred_events: Sequence[Event],
    *,
    duration_min: float,
    iou_thr: float = 0.5,
) -> dict[str, float]:
    """Event precision / recall / F1 and false alarms per minute.

    tp = matched events, fp = predicted events with no match (a false alarm),
    fn = true events with no match. false_alarms_per_min = fp / duration_min.
    Note: with short blinks (3-10 frames) IoU 0.5 is strict, a prediction shifted by a few
    frames can count as one false alarm AND one miss - report the iou_thr you used.
    """
    if duration_min <= 0:
        raise ValueError("duration_min must be > 0")
    tp = len(match_events(true_events, pred_events, iou_thr))
    fp = len(pred_events) - tp
    fn = len(true_events) - tp
    precision, recall, f1 = precision_recall_f1(tp, fp, fn)
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "false_alarms_per_min": fp / duration_min,
        "n_true": len(true_events),
        "n_pred": len(pred_events),
        "duration_min": float(duration_min),
        "iou_thr": float(iou_thr),
    }


def sequence_event_metrics(
    y_true,
    y_pred,
    *,
    fps: float,
    iou_thr: float = 0.5,
    min_len: int = 1,
    merge_gap: int = 0,
) -> dict[str, float]:
    """Event metrics for ONE sequence of frame labels (e.g. one subject or one video).

    min_len / merge_gap are applied to the PREDICTIONS only; ground-truth events are used as
    annotated. Duration = number of frames / fps.
    """
    if fps <= 0:
        raise ValueError("fps must be > 0")
    t, p = _pair(y_true, y_pred)
    if t.size == 0:
        raise ValueError("empty sequence")
    return event_metrics(
        events_from_frames(t),
        events_from_frames(p, min_len=min_len, merge_gap=merge_gap),
        duration_min=t.size / fps / 60.0,
        iou_thr=iou_thr,
    )


def aggregate_event_metrics(per_item: Mapping[str, Mapping[str, float]]) -> dict[str, dict[str, float]]:
    """Combine per-subject (or per-video) results from `event_metrics`.

    pooled: counts and durations are summed first, then precision / recall / F1 and false
            alarms per minute are computed on the totals (long sequences weigh more).
    macro:  plain mean of the per-item values (every subject weighs the same).
    With only a few test subjects (RT-BENE fold 3 = 4) look at both and at `per_item`.
    """
    if not per_item:
        raise ValueError("no items to aggregate")
    items = list(per_item.values())
    tp = int(sum(i["tp"] for i in items))
    fp = int(sum(i["fp"] for i in items))
    fn = int(sum(i["fn"] for i in items))
    minutes = float(sum(i["duration_min"] for i in items))
    precision, recall, f1 = precision_recall_f1(tp, fp, fn)
    pooled = {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "false_alarms_per_min": fp / minutes,
        "duration_min": minutes,
    }
    macro = {
        key: float(np.mean([i[key] for i in items]))
        for key in ("precision", "recall", "f1", "false_alarms_per_min")
    }
    return {"pooled": pooled, "macro": macro, "n_items": len(items)}  # type: ignore[dict-item]


# ----------------------------------------------- blink v2 baseline metrics (2026-12-04)
def balanced_accuracy(y_true, y_pred) -> float:
    """(recall of blink + recall of open) / 2; a class with no frames is left out of the mean."""
    c = confusion(y_true, y_pred)
    parts = []
    if c["tp"] + c["fn"]:
        parts.append(c["tp"] / (c["tp"] + c["fn"]))
    if c["tn"] + c["fp"]:
        parts.append(c["tn"] / (c["tn"] + c["fp"]))
    return float(np.mean(parts)) if parts else 0.0


def match_events_overlap(true_events: Sequence[Event], pred_events: Sequence[Event]) -> list[tuple[int, int]]:
    """One-to-one matching where a predicted blink matches a true blink if they overlap by >= 1 frame.
    Pairs with the longest overlap are taken first (ties by index), so a long prediction that covers two true
    blinks matches only one of them."""
    candidates = []
    for ti, t in enumerate(true_events):
        _check_event(t)
        for pi, p in enumerate(pred_events):
            _check_event(p)
            inter = min(t[1], p[1]) - max(t[0], p[0])
            if inter > 0:
                candidates.append((-inter, ti, pi))
    candidates.sort()
    used_t: set[int] = set()
    used_p: set[int] = set()
    out = []
    for _, ti, pi in candidates:
        if ti in used_t or pi in used_p:
            continue
        used_t.add(ti)
        used_p.add(pi)
        out.append((ti, pi))
    return sorted(out)


def event_overlap_metrics(true_events: Sequence[Event], pred_events: Sequence[Event]) -> dict[str, float]:
    """Event precision / recall / F1 with the overlap rule (match_events_overlap)."""
    tp = len(match_events_overlap(true_events, pred_events))
    fp, fn = len(pred_events) - tp, len(true_events) - tp
    p, r, f1 = precision_recall_f1(tp, fp, fn)
    return {"tp": tp, "fp": fp, "fn": fn, "precision": p, "recall": r, "f1": f1}


def blink_rate_mae(true_counts: Sequence[float], pred_counts: Sequence[float], minutes: Sequence[float]) -> float:
    """Mean over items (e.g. person tracks) of |predicted - true| blinks per minute."""
    t, p, mins = (np.asarray(x, dtype=np.float64) for x in (true_counts, pred_counts, minutes))
    if not (t.shape == p.shape == mins.shape) or t.ndim != 1:
        raise ValueError("true_counts, pred_counts and minutes must be 1-D and the same length")
    if len(t) == 0:
        return float("nan")
    if (mins <= 0).any():
        raise ValueError("minutes must be > 0")
    return float(np.mean(np.abs(p - t) / mins))
