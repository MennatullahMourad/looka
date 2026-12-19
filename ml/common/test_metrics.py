"""Tests for ml/common/metrics.py. Expected values were worked out by hand (see comments).

Run from the repo root:  python -m pytest ml/common/test_metrics.py -v
"""
from __future__ import annotations

import numpy as np
import pytest

from ml.common import metrics as m


# ------------------------------------------------------------ frame level
def test_frame_metrics_hand_computed():
    # idx:    0  1  2  3  4  5
    y_true = [0, 1, 1, 0, 1, 0]
    y_pred = [0, 1, 0, 1, 1, 0]
    r = m.frame_metrics(y_true, y_pred)
    assert (r["tp"], r["fp"], r["fn"], r["tn"]) == (2, 1, 1, 2)
    assert r["n"] == 6 and r["positives"] == 3
    # precision 2/3, recall 2/3, F1 = 2*2 / (2*2 + 1 + 1) = 2/3
    assert r["precision"] == pytest.approx(2 / 3)
    assert r["recall"] == pytest.approx(2 / 3)
    assert r["f1"] == pytest.approx(2 / 3)


def test_frame_metrics_no_predictions_gives_zero_not_nan():
    r = m.frame_metrics([1, 1, 0], [0, 0, 0])
    assert (r["precision"], r["recall"], r["f1"]) == (0.0, 0.0, 0.0)
    assert r["fn"] == 2


def test_frame_metrics_no_blinks_at_all_gives_zero_not_nan():
    r = m.frame_metrics([0, 0, 0], [0, 0, 0])
    assert (r["precision"], r["recall"], r["f1"]) == (0.0, 0.0, 0.0)
    assert r["tn"] == 3


def test_bool_arrays_are_accepted():
    r = m.frame_metrics(np.array([True, False]), np.array([True, True]))
    assert (r["tp"], r["fp"]) == (1, 1)


def test_label_half_is_rejected():
    # RT-BENE label 0.5 must be dropped before the metrics are called
    with pytest.raises(ValueError, match="0.5"):
        m.frame_metrics([0, 0.5, 1], [0, 1, 1])


def test_length_mismatch_and_wrong_shape_are_rejected():
    with pytest.raises(ValueError, match="length"):
        m.frame_metrics([0, 1], [0, 1, 1])
    with pytest.raises(ValueError, match="1-D"):
        m.frame_metrics([[0, 1]], [[0, 1]])


# ----------------------------------------------------------- score based
def test_average_precision_perfect_and_hand_computed():
    assert m.average_precision([1, 1, 0, 0], [0.9, 0.8, 0.3, 0.1]) == pytest.approx(1.0)
    # ranking by score: 1, 0, 1, 0  -> precision at the two positives = 1/1 and 2/3
    # AP = (1/2) * (1 + 2/3) = 5/6
    assert m.average_precision([1, 0, 1, 0], [0.9, 0.8, 0.7, 0.6]) == pytest.approx(5 / 6)


def test_average_precision_ties_do_not_depend_on_order():
    # one group of equal scores: precision 1/2 at recall 1  -> AP = 0.5
    assert m.average_precision([1, 0], [0.5, 0.5]) == pytest.approx(0.5)
    assert m.average_precision([0, 1], [0.5, 0.5]) == pytest.approx(0.5)


def test_average_precision_matches_textbook_formula_on_random_data():
    # no ties (continuous scores): AP = mean over positives of precision at that rank
    rng = np.random.default_rng(0)
    y = (rng.random(500) < 0.1).astype(int)
    s = rng.random(500) + 0.5 * y
    order = np.argsort(-s)
    y_sorted = y[order]
    ranks = np.flatnonzero(y_sorted == 1) + 1          # 1-based ranks of the positives
    expected = np.mean(np.arange(1, ranks.size + 1) / ranks)
    assert m.average_precision(y, s) == pytest.approx(expected)


def test_average_precision_needs_positives_and_valid_scores():
    with pytest.raises(ValueError, match="positive"):
        m.average_precision([0, 0, 0], [0.1, 0.2, 0.3])
    with pytest.raises(ValueError, match="NaN"):
        m.average_precision([1, 0], [np.nan, 0.2])
    with pytest.raises(ValueError, match="length"):
        m.average_precision([1, 0], [0.2])


def test_best_f1_threshold_hand_computed():
    y = [1, 1, 0, 0, 1, 0]
    s = [0.9, 0.8, 0.7, 0.4, 0.3, 0.1]
    # F1 at t = 0.9, 0.8, 0.7, 0.4, 0.3, 0.1:  0.5, 0.8, 2/3, 4/7, 0.75, 2/3
    thr, f1 = m.best_f1_threshold(y, s)
    assert thr == pytest.approx(0.8)
    assert f1 == pytest.approx(0.8)
    # applying the threshold really gives that F1
    pred = (np.asarray(s) >= thr).astype(int)
    assert m.frame_metrics(y, pred)["f1"] == pytest.approx(f1)


def test_best_f1_threshold_tie_returns_highest_threshold():
    # t = 4 -> tp1 fp0 fn1 -> F1 2/3 ;  t = 1 -> tp2 fp2 fn0 -> F1 4/6 = 2/3  (a tie)
    thr, f1 = m.best_f1_threshold([1, 0, 0, 1], [4.0, 3.0, 2.0, 1.0])
    assert thr == pytest.approx(4.0)
    assert f1 == pytest.approx(2 / 3)


def test_best_f1_threshold_matches_brute_force():
    rng = np.random.default_rng(1)
    y = (rng.random(300) < 0.15).astype(int)
    s = np.round(rng.random(300) + 0.6 * y, 2)         # rounded -> many ties on purpose
    thr, f1 = m.best_f1_threshold(y, s)
    brute = max(m.frame_metrics(y, (s >= t).astype(int))["f1"] for t in np.unique(s))
    assert f1 == pytest.approx(brute)
    assert m.frame_metrics(y, (s >= thr).astype(int))["f1"] == pytest.approx(f1)


# ------------------------------------------------------------- events
def test_events_from_frames_basic():
    y = [0, 1, 1, 0, 1, 0, 0, 1, 1, 1]
    assert m.events_from_frames(y) == [(1, 3), (4, 5), (7, 10)]
    assert m.events_from_frames(y, min_len=2) == [(1, 3), (7, 10)]
    # gap between (1,3) and (4,5) is 1 frame -> joined; gap to (7,10) is 2 frames
    assert m.events_from_frames(y, merge_gap=1) == [(1, 5), (7, 10)]
    assert m.events_from_frames(y, merge_gap=2) == [(1, 10)]


def test_events_from_frames_edges_and_empty():
    assert m.events_from_frames([0, 0, 0]) == []
    assert m.events_from_frames([1, 1, 1]) == [(0, 3)]
    assert m.events_from_frames([1, 0, 0, 1]) == [(0, 1), (3, 4)]
    assert m.events_from_frames([]) == []


def test_min_len_is_applied_after_merging():
    y = [1, 0, 1, 0, 0, 0]
    assert m.events_from_frames(y, min_len=3) == []
    assert m.events_from_frames(y, min_len=3, merge_gap=1) == [(0, 3)]


def test_events_from_frames_bad_arguments():
    with pytest.raises(ValueError):
        m.events_from_frames([1], min_len=0)
    with pytest.raises(ValueError):
        m.events_from_frames([1], merge_gap=-1)


def test_temporal_iou():
    assert m.temporal_iou((0, 4), (0, 4)) == 1.0
    assert m.temporal_iou((0, 4), (2, 6)) == pytest.approx(1 / 3)   # inter 2, union 4+4-2
    assert m.temporal_iou((0, 2), (3, 5)) == 0.0                    # disjoint
    assert m.temporal_iou((0, 2), (2, 4)) == 0.0                    # touching, no frame shared
    with pytest.raises(ValueError):
        m.temporal_iou((3, 3), (0, 4))


def test_match_events_shift_tolerance():
    true = [(10, 15)]
    assert m.match_events(true, [(11, 16)]) == [(0, 0)]   # IoU 4/6 = 0.67 -> match
    assert m.match_events(true, [(13, 18)]) == []         # IoU 2/8 = 0.25 -> no match
    assert m.match_events(true, [(13, 18)], iou_thr=0.2) == [(0, 0)]


def test_match_events_is_one_to_one_and_prefers_best_overlap():
    # two predictions on one true event: only the better one is matched
    assert m.match_events([(0, 10)], [(0, 10), (1, 9)]) == [(0, 0)]
    # (1,11) has IoU 9/11, (2,12) has IoU 8/12 -> prediction 1 wins
    assert m.match_events([(0, 10)], [(2, 12), (1, 11)]) == [(0, 1)]
    # one prediction overlapping two true events is used once
    assert m.match_events([(0, 10), (8, 20)], [(0, 10)], iou_thr=0.05) == [(0, 0)]


def test_match_events_bad_threshold():
    with pytest.raises(ValueError):
        m.match_events([(0, 5)], [(0, 5)], iou_thr=0)


def test_event_metrics_hand_computed():
    true = [(0, 5), (20, 25), (40, 45)]
    pred = [(0, 5), (21, 26), (60, 65)]
    # (21,26) vs (20,25): inter 4, union 6 -> 0.67 -> match.  (60,65) false alarm.  (40,45) missed.
    r = m.event_metrics(true, pred, duration_min=2.0)
    assert (r["tp"], r["fp"], r["fn"]) == (2, 1, 1)
    assert r["precision"] == pytest.approx(2 / 3)
    assert r["recall"] == pytest.approx(2 / 3)
    assert r["f1"] == pytest.approx(2 / 3)
    assert r["false_alarms_per_min"] == pytest.approx(0.5)
    assert (r["n_true"], r["n_pred"]) == (3, 3)


def test_event_metrics_empty_cases():
    r = m.event_metrics([(0, 5), (9, 12), (30, 33)], [], duration_min=1.0)
    assert (r["tp"], r["fp"], r["fn"]) == (0, 0, 3)
    assert (r["precision"], r["recall"], r["f1"], r["false_alarms_per_min"]) == (0.0, 0.0, 0.0, 0.0)

    r = m.event_metrics([], [(0, 5), (9, 12)], duration_min=4.0)
    assert (r["tp"], r["fp"], r["fn"]) == (0, 2, 0)
    assert r["false_alarms_per_min"] == pytest.approx(0.5)
    assert r["f1"] == 0.0

    with pytest.raises(ValueError):
        m.event_metrics([], [], duration_min=0)


def _one_minute_sequence():
    """1800 frames at 30 fps = exactly 1 minute. Three real blinks."""
    y = np.zeros(1800, dtype=int)
    for a, b in [(100, 106), (400, 406), (900, 907)]:
        y[a:b] = 1
    return y


def test_sequence_event_metrics_hand_computed():
    y_true = _one_minute_sequence()
    y_pred = np.zeros_like(y_true)
    y_pred[100:106] = 1        # exact
    y_pred[401:407] = 1        # shifted by one frame: IoU 5/7 = 0.71 -> match
    y_pred[1500:1505] = 1      # false alarm; the blink at 900 is missed
    r = m.sequence_event_metrics(y_true, y_pred, fps=30)
    assert (r["tp"], r["fp"], r["fn"]) == (2, 1, 1)
    assert r["duration_min"] == pytest.approx(1.0)
    assert r["false_alarms_per_min"] == pytest.approx(1.0)


def test_sequence_event_metrics_merge_gap_removes_flicker():
    y_true = np.zeros(300, dtype=int)
    y_true[100:106] = 1
    y_pred = np.zeros(300, dtype=int)
    y_pred[100:103] = 1
    y_pred[104:106] = 1        # one frame of flicker at 103
    plain = m.sequence_event_metrics(y_true, y_pred, fps=30)
    merged = m.sequence_event_metrics(y_true, y_pred, fps=30, merge_gap=1)
    assert (plain["tp"], plain["fp"]) == (1, 1)    # (100,103) IoU 0.5 matches, (104,106) is a false alarm
    assert (merged["tp"], merged["fp"]) == (1, 0)


def test_sequence_event_metrics_bad_input():
    with pytest.raises(ValueError, match="fps"):
        m.sequence_event_metrics([0, 1], [0, 1], fps=0)
    with pytest.raises(ValueError, match="empty"):
        m.sequence_event_metrics([], [], fps=30)


# --------------------------------------------------------- aggregation
def test_aggregate_event_metrics_pooled_and_macro():
    a = m.event_metrics([(0, 5), (20, 25), (40, 45)], [(0, 5), (21, 26), (60, 65)], duration_min=1.0)
    b = m.event_metrics([(0, 5)], [(0, 5)], duration_min=3.0)
    agg = m.aggregate_event_metrics({"s01": a, "s02": b})
    p, mac = agg["pooled"], agg["macro"]
    # pooled: tp 2+1, fp 1+0, fn 1+0, 4 minutes
    assert (p["tp"], p["fp"], p["fn"]) == (3, 1, 1)
    assert p["precision"] == pytest.approx(3 / 4)
    assert p["recall"] == pytest.approx(3 / 4)
    assert p["f1"] == pytest.approx(6 / 8)
    assert p["false_alarms_per_min"] == pytest.approx(1 / 4)
    # macro: mean of the two subjects
    assert mac["precision"] == pytest.approx((2 / 3 + 1) / 2)
    assert mac["false_alarms_per_min"] == pytest.approx((1.0 + 0.0) / 2)
    assert agg["n_items"] == 2


def test_aggregate_event_metrics_empty_is_rejected():
    with pytest.raises(ValueError):
        m.aggregate_event_metrics({})


# ----------------------------------------------- blink v2 baseline metrics
def test_balanced_accuracy():
    #            blink recall 1/2, open recall 3/4 -> 0.625
    assert m.balanced_accuracy([1, 1, 0, 0, 0, 0], [1, 0, 0, 0, 0, 1]) == pytest.approx(0.625)
    assert m.balanced_accuracy([0, 0, 0], [0, 0, 0]) == 1.0  # no blinks: only the open class counts
    assert m.balanced_accuracy([0, 0, 1, 1], [0, 0, 0, 0]) == 0.5  # always-open


def test_event_overlap_matching():
    true = [(0, 3), (10, 13), (20, 23)]
    pred = [(2, 4), (9, 21), (30, 32)]  # touches #0; one long run over #1 and #2; one false alarm
    assert m.match_events_overlap(true, pred) == [(0, 0), (1, 1)]  # the long run matches only one
    r = m.event_overlap_metrics(true, pred)
    assert (r["tp"], r["fp"], r["fn"]) == (2, 1, 1)
    assert r["f1"] == pytest.approx(2 / 3)
    assert m.match_events_overlap([(0, 3)], [(3, 5)]) == []  # stop is exclusive: no shared frame
    assert m.event_overlap_metrics([], [])["f1"] == 0.0


def test_blink_rate_mae():
    # 2 tracks: 10 true vs 12 counted in 1 min (2/min), 5 vs 5 in 0.5 min (0) -> 1.0
    assert m.blink_rate_mae([10, 5], [12, 5], [1.0, 0.5]) == pytest.approx(1.0)
    assert m.blink_rate_mae([3], [0], [0.5]) == pytest.approx(6.0)
    with pytest.raises(ValueError):
        m.blink_rate_mae([1], [1], [0])
