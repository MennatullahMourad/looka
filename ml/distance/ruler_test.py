"""Analyse a ruler test: pairs of (true_cm from the ruler, estimated_cm from the formula).

Metrics:
  - mae_cm:            mean |estimated - true|
  - bias_cm:           mean (estimated - true); > 0 means the formula says "farther" than reality
  - within_3cm_pct:    % of pairs with |estimated - true| <= 3 cm
  - false_ok:          truly too close (true < 30) but estimated ok (>= 30)  -> missed alert
  - false_too_close:   truly ok (true >= 30) but estimated too close (< 30)   -> false alarm
"""
from __future__ import annotations

from ml.distance.distance import TOO_CLOSE_CM, _check_positive, classify_too_close

TOLERANCE_CM = 3.0


def analyse(pairs, threshold_cm: float = TOO_CLOSE_CM, tolerance_cm: float = TOLERANCE_CM) -> dict:
    """pairs: iterable of (true_cm, estimated_cm). Returns a dict of metrics."""
    pairs = [(_check_positive("true_cm", t), _check_positive("estimated_cm", e)) for t, e in pairs]
    if not pairs:
        raise ValueError("pairs is empty")
    errors = [e - t for t, e in pairs]
    n = len(pairs)
    false_ok = sum(1 for t, e in pairs
                   if classify_too_close(t, threshold_cm) and not classify_too_close(e, threshold_cm))
    false_too_close = sum(1 for t, e in pairs
                          if not classify_too_close(t, threshold_cm) and classify_too_close(e, threshold_cm))
    return {
        "n": n,
        "mae_cm": sum(abs(x) for x in errors) / n,
        "bias_cm": sum(errors) / n,
        "within_3cm_pct": 100.0 * sum(1 for x in errors if abs(x) <= tolerance_cm) / n,
        "false_ok": false_ok,
        "false_too_close": false_too_close,
        "n_truly_too_close": sum(1 for t, _ in pairs if classify_too_close(t, threshold_cm)),
    }
