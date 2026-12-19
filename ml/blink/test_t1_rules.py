"""T1 rules on made-up score traces (15 fps). No real data."""
from __future__ import annotations

import math

from ml.blink import t1_rules as t1

FPS = 15


def trace(seconds: float, base, blinks_at=(), blink_ms=200, peak=0.8, left_only=False):
    """rows with blinkL/blinkR = base(t) plus closed periods at `blinks_at` (s)"""
    rows = []
    for i in range(int(seconds * FPS)):
        t = i / FPS
        b = base(t) if callable(base) else base
        bl = br = b
        if any(a <= t < a + blink_ms / 1000 for a in blinks_at):
            bl = peak
            br = b if left_only else peak
        rows.append({"tMs": str(int(t * 1000)), "face": "1", "blinkL": f"{bl:.3f}", "blinkR": f"{br:.3f}"})
    return rows


def app_rule(rows, close=0.30, open_=0.18, max_ms=1000):
    """the app's counter (BlinkDetector.kt): count on reopening if closed <= max_ms"""
    n, closed_at = 0, None
    for r in rows:
        t, s = int(r["tMs"]), (float(r["blinkL"]) + float(r["blinkR"])) / 2
        if closed_at is None and s >= close:
            closed_at = t
        elif closed_at is not None and s < open_:
            n += t - closed_at <= max_ms
            closed_at = None
    return n


def test_normal_blinks_all_counted():
    rows = trace(60, 0.05, blinks_at=[2 + 4 * k for k in range(14)])
    assert len(t1.detect(rows)) == 14


def test_lowered_lids_while_reading():
    """rest level 0.45 (looking down) with 10 real blinks on top: the app misses them, T1 finds them"""
    rows = trace(60, 0.45, blinks_at=[3 + 5.5 * k for k in range(10)], peak=0.95)
    assert app_rule(rows) == 0
    assert len(t1.detect(rows)) == 10


def test_lid_flicker_is_not_blinks():
    """reading: the score wobbles around the app's thresholds (0.12..0.38) with no real blink"""
    rows = trace(60, lambda t: 0.25 + 0.13 * math.sin(2 * math.pi * t / 1.2))
    assert app_rule(rows) >= 40  # the app counts the wobble
    assert len(t1.detect(rows)) == 0


def test_long_closure_and_one_eye_rejected():
    long = trace(20, 0.05, blinks_at=[5], blink_ms=900)
    assert t1.detect(long) == []
    wink = trace(20, 0.05, blinks_at=[5, 10], left_only=True)
    assert t1.detect(wink) == []


def cnn_trace(seconds: float, base, blinks_at=(), blink_ms=200, peak=0.9, blend=0.05, gap=None):
    """rows with cnnScore = base(t) plus closed periods; blinkL/blinkR stay low (blendshape misses them, as on the A36).
    `gap` = (from_s, to_s) with no cnnScore (window not full / CNN off)."""
    rows = []
    for i in range(int(seconds * FPS)):
        t = i / FPS
        s = base(t) if callable(base) else base
        if any(a <= t < a + blink_ms / 1000 for a in blinks_at):
            s = peak
        score = "" if gap and gap[0] <= t < gap[1] else f"{s:.3f}"
        rows.append({"tMs": str(int(t * 1000)), "face": "1", "blinkL": f"{blend:.3f}", "blinkR": f"{blend:.3f}", "cnnScore": score})
    return rows


def test_t1_cnn_params_fixed_in_advance():
    p = t1.T1_CNN
    assert (p.close_abs, p.delta, p.hyst, p.base_s, p.min_ms, p.max_ms, p.max_lr) == (0.3154, 0.20, 0.10, 2.0, 60, 500, None)


def test_t1_cnn_counts_cnn_blinks_the_blendshape_misses():
    rows = cnn_trace(60, 0.05, blinks_at=[2 + 4 * k for k in range(14)])
    assert len(t1.detect_cnn(rows)) == 14
    assert t1.detect(rows) == []  # blendshape columns stay low: the blendshape T1 sees nothing


def test_t1_cnn_threshold_is_the_k9_json_one():
    # a closing that peaks at 0.30 (< 0.3154) is not a blink; 0.33 is
    assert t1.detect_cnn(cnn_trace(20, 0.02, blinks_at=[5, 10], peak=0.30)) == []
    assert len(t1.detect_cnn(cnn_trace(20, 0.02, blinks_at=[5, 10], peak=0.33))) == 2


def test_t1_cnn_raised_level_long_closure_and_missing_scores():
    # looking down: score rests at 0.45, 10 real blinks on top -> found (relative threshold)
    assert len(t1.detect_cnn(cnn_trace(60, 0.45, blinks_at=[3 + 5.5 * k for k in range(10)], peak=0.95))) == 10
    # a 900 ms closure is not a blink
    assert t1.detect_cnn(cnn_trace(20, 0.05, blinks_at=[5], blink_ms=900)) == []
    # rows without cnnScore are skipped: the blink inside the gap is not counted, the others are
    assert len(t1.detect_cnn(cnn_trace(30, 0.05, blinks_at=[4, 12, 20], gap=(11, 14)))) == 2


def test_t1_cnn_has_no_left_right_check():
    rows = cnn_trace(20, 0.05, blinks_at=[5, 10])
    for r in rows:  # very different blendshape eyes must not matter for the CNN variant
        r["blinkL"], r["blinkR"] = "0.900", "0.000"
    assert len(t1.detect_cnn(rows)) == 2


def test_as_column_cnn():
    rows = cnn_trace(10, 0.05, blinks_at=[2, 6])
    col = t1.as_column(rows, t1.T1_CNN, name="t1_cnn", cnn=True)
    assert sum(r["t1_cnn"] == "1" for r in col) == 2


def test_as_column_marks_blink_frames():
    rows = trace(10, 0.05, blinks_at=[2, 6])
    col = t1.as_column(rows)
    assert sum(r["t1"] == "1" for r in col) == 2
