"""Sampling / event logic of ml/notebooks/mpeblink_visual_check_colab.py (no Drive, no images)."""
import importlib.util
from pathlib import Path

import numpy as np

CELL = Path(__file__).resolve().parents[1] / "notebooks" / "mpeblink_visual_check_colab.py"
spec = importlib.util.spec_from_file_location("visual_cell", CELL)
cell = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cell)


def test_pick_rows_only_status0_and_the_label():
    meta = [("a", np.array([0, 1, 0, 0]), np.array([1, 1, 0, 1])), ("b", np.array([0, 0]), np.array([0, 1]))]
    rows = cell.pick_rows(meta, 10, 1, np.random.default_rng(0))
    assert sorted(rows) == [("a", 0), ("a", 3), ("b", 1)]
    assert cell.pick_rows(meta, 2, 0, np.random.default_rng(0)) and len(cell.pick_rows(meta, 2, 0, np.random.default_rng(0))) == 2


def test_event_windows_marks_blink_frames_and_gaps():
    person = np.array([0] * 8)
    frame = np.array([0, 1, 2, 3, 4, 5, 6, 7])
    blink = np.array([0, 0, 0, 1, 1, 0, 0, 0])
    status = np.array([0, 0, 1, 0, 0, 0, 0, 0])  # frame 2 had no face
    (win,) = cell.event_windows(person, frame, blink, status, before=2, after=1)
    assert [f for f, _, _ in win] == [1, 2, 3, 4, 5]
    assert [b for _, _, b in win] == [False, False, True, True, False]
    assert win[1][1] is None  # no face -> no patch
