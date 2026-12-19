"""Quality rules on logged signals: pure functions, no I/O.

rules.py works on a photo; these work on what the phone logs (frames_*.csv) plus the light sensor.
`cfg` is {name: value} from quality_config.json. Every threshold there is provisional, none is measured.

A frame is a dict: tMs (ms), face (bool), brightness (mean gray 0-255) and, optionally, gray_std
(spread of the gray levels inside the picture). The app does not log gray_std yet, so without it the
"covered lens" part of is_camera_blocked can never fire: a dark room and a covered camera look the same
from the mean alone.
"""
from __future__ import annotations

from statistics import median
from typing import Callable, Mapping, Sequence


def is_dark(brightness_window: Sequence[float], dark_mean: float) -> bool:
    """True when the median brightness of the window is below dark_mean. An empty window is not dark."""
    return bool(brightness_window) and median(brightness_window) < dark_mean


def _trailing_s(frames: Sequence[Mapping], keep: Callable[[Mapping], bool], max_gap_s: float) -> float:
    """Seconds covered by the unbroken run of frames at the END of the window for which keep() is true."""
    first = last = None
    for f in reversed(frames):
        if not keep(f) or (first is not None and first - f["tMs"] > max_gap_s * 1000):
            break
        first = f["tMs"]
        last = f["tMs"] if last is None else last
    return 0.0 if first is None else (last - first) / 1000


def is_camera_blocked(frames_window: Sequence[Mapping], cfg: Mapping, screen_on: bool = True) -> bool:
    """Judged at the last frame of the window. True if the screen is on and either
    - the picture has been very dark AND uniform for blocked_cover_s, or
    - there has been no face for blocked_no_face_s."""
    if not screen_on:
        return False

    def covered(f: Mapping) -> bool:
        std = f.get("gray_std")
        return std is not None and f["brightness"] < cfg["blocked_dark_mean"] and std <= cfg["blocked_gray_std_max"]

    gap = cfg["max_gap_s"]
    return (_trailing_s(frames_window, covered, gap) >= cfg["blocked_cover_s"]
            or _trailing_s(frames_window, lambda f: not f["face"], gap) >= cfg["blocked_no_face_s"])


def lux_rule(lux: float, cfg: Mapping) -> str:
    """'too_dark' | 'ok' | 'too_bright' from an ambient-light reading."""
    if lux < 0:
        raise ValueError("lux cannot be negative")
    if lux < cfg["lux_too_dark_below"]:
        return "too_dark"
    return "too_bright" if lux > cfg["lux_too_bright_above"] else "ok"


def landmark_jitter(irisPx_series: Sequence[float | None], headDeg_series: Sequence[float | None],
                    cfg: Mapping) -> float | None:
    """T7 score of how unsteady the landmarks are; 0 = still, 1.0 = at a limit, None = too little data.

    For each series: the median absolute change between NEIGHBOURING frames (a missing value breaks the
    pair), iris as a share of the median iris size. Each is divided by its limit; the score is the larger.
    Real head or phone movement raises it too."""
    if len(irisPx_series) != len(headDeg_series):
        raise ValueError("the two series must be frame-aligned (same length)")

    def steps(series):
        return [abs(b - a) for a, b in zip(series, series[1:]) if a is not None and b is not None]

    parts = []
    iris_steps = steps(irisPx_series)
    if len(iris_steps) >= cfg["jitter_min_pairs"]:
        size = median(v for v in irisPx_series if v is not None)
        if size > 0:
            parts.append(median(iris_steps) / size / cfg["jitter_iris_rel"])
    head_steps = steps(headDeg_series)
    if len(head_steps) >= cfg["jitter_min_pairs"]:
        parts.append(median(head_steps) / cfg["jitter_head_deg"])
    return max(parts) if parts else None
