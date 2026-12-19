"""Tests for ml/blink/a36_eval.py on made-up rows (no real data)."""
from __future__ import annotations

from ml.blink import a36_eval as ev

WALL0 = 1_764_400_000_000  # ms


def _logs(blink_s: list[float], restart_at_s: float | None = None):
    """frames at 10 fps for 300 s and one seconds row per second; the service may restart once."""
    frames, seconds = [], []
    base = 0
    for i in range(3000):
        wall_ms = WALL0 + i * 100
        if restart_at_s is not None and i * 100 == restart_at_s * 1000:
            base = i * 100 - 5  # tMs starts again near 0
        t_ms = i * 100 - base
        hit = any(abs(i * 100 / 1000 - b) < 0.05 for b in blink_s)
        frames.append({"tMs": str(t_ms), "blink": "1" if hit else "0", "shadowBlink": "0"})
        if i % 10 == 0:
            seconds.append({"wallMs": str(wall_ms), "tMs": str(t_ms)})
    return frames, seconds


def test_phone_blinks_wall_clock_and_restart():
    frames, seconds = _logs([10.0, 200.0], restart_at_s=100)
    got = ev.phone_blinks(frames, seconds)
    assert [round(t - WALL0 / 1000, 1) for t in got] == [10.0, 200.0]


def test_match_is_one_to_one_within_tolerance():
    assert ev.match([1.0, 2.0, 3.0], [1.3, 1.4, 5.0]) == 1
    assert ev.match([1.0, 2.0], [1.5, 2.5]) == 2
    assert ev.match([1.0], [1.7]) == 0


def test_shift_found_and_scores():
    blinks = [5.0 + 4 * k for k in range(70)]  # 15 / min for ~4.7 min
    frames, seconds = _logs(blinks + [150.05, 151.55])  # 2 extra phone blinks the observer did not tap
    phone = ev.phone_blinks(frames, seconds)
    w = WALL0 / 1000
    late = 0.35  # observer taps 0.35 s late, and misses 2 blinks
    taps = [w + b + late for b in blinks if b not in (45.0, 85.0)]
    run = ev.Run("R1", w + 0, w + 290, taps, [])
    res = ev.evaluate(run, phone)
    assert -0.45 <= res["shift_s"] <= -0.25
    assert res["taps"] == 68 and res["phone"] == 72 and res["matched"] == 68
    assert res["recall"] == 1.0 and res["precision_lb"] == round(68 / 72, 3)
    assert res["mae_per_min"] == 1.0  # minutes: 1 missed tap, 1 missed tap, 2 extra phone blinks, 0 -> 4 / 4


def test_read_taps_groups_runs_and_stop():
    rows = [
        {"run": "R1", "startMs": "1000", "kind": "mark", "tapMs": "1500", "tapTime": ""},
        {"run": "R1", "startMs": "1000", "kind": "blink", "tapMs": "3000", "tapTime": ""},
        {"run": "R2", "startMs": "900000", "kind": "blink", "tapMs": "901000", "tapTime": ""},
        {"run": "R1", "startMs": "1000", "kind": "stop", "tapMs": "601000", "tapTime": ""},
        {"run": "R2", "startMs": "900000", "kind": "stop", "tapMs": "", "tapTime": ""},
    ]
    runs = ev.read_taps(rows)
    assert [r.name for r in runs] == ["R1", "R2"]
    assert runs[0].marks == [1.5] and runs[0].taps == [3.0] and runs[0].stop == 601.0
    assert runs[1].stop == 901.0  # no stop time: the last tap


def _score_rows(scores, face="1"):
    return [{"tMs": str(i * 66), "face": face, "cnnScore": "" if s is None else f"{s:.3f}"} for i, s in enumerate(scores)]


def test_phone_rule_column_replays_the_detector():
    rule = (0.45, 0.36, 2, 15)
    col = lambda sc: [r["x"] for r in ev.phone_rule_column(_score_rows(sc), rule, "x")]
    # 1-frame closure: below min 2 -> no blink; 3-frame run with hysteresis (0.40 keeps it closed) -> blink on reopening
    assert col([0.1, 0.9, 0.1]) == ["0", "0", "0"]
    assert col([0.1, 0.5, 0.40, 0.36, 0.35]) == ["0", "0", "0", "0", "1"]
    # 20 closed scores = longer than max 15 -> not a blink
    assert "1" not in col([0.9] * 20 + [0.1])
    # a missing score ends the run without a blink
    assert col([0.9, 0.9, None, 0.1]) == ["0", "0", "0", "0"]
    # a restart (tMs goes back) also resets
    rows = _score_rows([0.9, 0.9]) + [{"tMs": "10", "face": "1", "cnnScore": "0.100"}]
    assert [r["x"] for r in ev.phone_rule_column(rows, rule, "x")] == ["0", "0", "0"]
    # no face: no decision
    assert [r["x"] for r in ev.phone_rule_column(_score_rows([0.9, 0.9, 0.1], face="0"), rule, "x")] == ["0", "0", "0"]


def test_k9_rule2_unset_until_frozen_and_skips_k5_runs():
    assert ev.K9_RULE2 is None or len(ev.K9_RULE2) == 4
    assert "k5" in ev.K9_RULE2_SKIP
