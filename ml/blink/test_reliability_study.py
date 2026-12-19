"""Made-up numbers only."""
import numpy as np
import pytest

from ml.blink import counting_eval as ce
from ml.blink import reliability_study as rs


def test_head_angle_matches_app_definition():
    assert rs.head_angle(0, 0) == pytest.approx(0)
    assert rs.head_angle(30, 0) == pytest.approx(30)
    assert rs.head_angle(0, -40) == pytest.approx(40)
    assert rs.head_angle(30, 40) > 40


def test_bins():
    e = rs.ANGLE_BINS
    assert rs.bin_index(0, e) == 0 and rs.bin_index(19.9, e) == 1 and rs.bin_index(85, e) == len(e) - 2
    assert rs.bin_index(float("nan"), e) is None


def test_stability_window():
    t = [i / 15 for i in range(60)]
    steady = rs.stability(t, [20.0] * 60, 1.0)
    assert np.isnan(steady[0]) and steady[-1] == pytest.approx(0)
    shaky = rs.stability(t, [20.0 + (i % 2) * 4 for i in range(60)], 1.0)
    assert shaky[-1] == pytest.approx(0.2, abs=0.02)


def test_event_outcomes_found_and_missed():
    n = 600
    blink = np.zeros(n, np.int8)
    for s in (100, 300, 500):
        blink[s:s + 4] = 1
    rows = {"clip": np.array(["val/a"] * n), "person": np.zeros(n, int), "frame": np.arange(n), "blink": blink}
    score = np.full(n, 0.05)
    score[100:104] = 0.95   # found
    score[500:504] = 0.95   # found
    score[200:204] = 0.95   # false blink; the one at 300 is missed
    prep = ce.prepare(rows)
    trues, preds = rs.event_outcomes(prep, score, rs.V2_RULE)
    assert sorted(f for *_, f in trues) == [False, True, True]
    assert sorted(r for *_, r in preds) == [False, True, True]
