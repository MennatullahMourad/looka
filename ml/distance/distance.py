"""Screen distance from the pinhole-camera formula (NOT a trained model).

IDEA.md: "Pinhole-camera formula from iris size (MediaPipe landmarks) + per-phone
calibration." CONTRACT.md: too_close = distance < 30 cm (persistence over N s is
handled by the decision engine, not here).

Pinhole model:   measured_px = focal_px * real_size_cm / distance_cm
  -> distance:   distance_cm = focal_px * real_size_cm / measured_px
  -> focal:      focal_px    = measured_px * distance_cm / real_size_cm

real_size_cm (e.g. iris diameter) has NO default on purpose: neither CONTRACT.md
nor IDEA.md gives a value, so the caller must pass it.
"""
from __future__ import annotations

import math

TOO_CLOSE_CM = 30.0  # CONTRACT.md / IDEA.md: fixed 30 cm threshold


def _check_positive(name: str, value: float) -> float:
    """Raise ValueError unless value is a finite number > 0."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, got {value!r}")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and > 0, got {value!r}")
    return float(value)


def calibrate_focal_px(known_distance_cm: float, real_size_cm: float, measured_px: float) -> float:
    """One-time per phone: object of real_size_cm held at known_distance_cm measures measured_px."""
    d = _check_positive("known_distance_cm", known_distance_cm)
    size = _check_positive("real_size_cm", real_size_cm)
    px = _check_positive("measured_px", measured_px)
    return px * d / size


def estimate_distance_cm(focal_px: float, real_size_cm: float, measured_px: float) -> float:
    """Distance (cm) of an object of real_size_cm that appears measured_px wide."""
    f = _check_positive("focal_px", focal_px)
    size = _check_positive("real_size_cm", real_size_cm)
    px = _check_positive("measured_px", measured_px)
    return f * size / px


def calibrate_iris_scale(known_distance_cm: float, iris_px_samples: list[float]) -> float:
    """Calibrate with the child's own iris (PROJECT.md task: child-iris calibration).

    The child holds the phone at known_distance_cm (parent's ruler entry, CONTRACT
    calibrate({ knownDistanceCm })); iris_px_samples are iris diameters in px from
    several frames. Returns scale_px_cm = focal_px * real_iris_cm, so the real iris
    size never has to be known. The median damps landmark jitter / outlier frames.
    """
    if isinstance(iris_px_samples, (str, bytes)) or not hasattr(iris_px_samples, "__iter__"):
        raise ValueError(f"iris_px_samples must be a list of numbers, got {iris_px_samples!r}")
    samples = sorted(_check_positive("iris_px_samples item", v) for v in iris_px_samples)
    if not samples:
        raise ValueError("iris_px_samples must not be empty")
    n = len(samples)
    median_px = samples[n // 2] if n % 2 else (samples[n // 2 - 1] + samples[n // 2]) / 2
    return calibrate_focal_px(known_distance_cm, 1.0, median_px)  # real size folded into scale


def estimate_distance_from_scale(scale_px_cm: float, iris_px: float) -> float:
    """Distance (cm) from a child-iris scale (calibrate_iris_scale) and the current iris px."""
    return estimate_distance_cm(scale_px_cm, 1.0, iris_px)


def classify_too_close(distance_cm: float, threshold_cm: float = TOO_CLOSE_CM) -> bool:
    """True when distance_cm < threshold_cm (exactly 30 cm counts as ok, as in CONTRACT.md)."""
    d = _check_positive("distance_cm", distance_cm)
    t = _check_positive("threshold_cm", threshold_cm)
    return d < t
