"""T1, step 1: rule post-processing of the phone's blink signal (no new model yet).

Problem: while reading, the eyes look down, the lids drop, and MediaPipe's eyeBlink scores stay high for a
long time. The app's counter (fixed thresholds 0.30 / 0.18, BlinkDetector.kt, rate15-002) then counts
"blinks" that are not blinks, or misses real blinks on top of the raised level.

Rules (all on the T0 frame log: tMs, face, blinkL, blinkR; numbers only):
  1. score = mean(blinkL, blinkR) on frames with a face.
  2. Relative threshold: the eye's "rest level" is the rolling median of the score over the last BASE_S
     seconds (frames inside a blink are left out). A blink starts when score >= max(close_abs, rest + delta)
     and ends when score < start_threshold - hyst. So a lowered lid (high rest level) needs a real extra
     closing to count.
  3. Duration: a blink lasts min_ms..max_ms (real blinks ~100-400 ms; a long "closure" while reading is
     looking down, not a blink).
  4. Both eyes: |blinkL - blinkR| at the peak <= max_lr (a one-eye drop is a squint or a wink).
Head pitch is NOT used yet: its sign on the A36 is still unchecked (QualityGuard.pitchDeg).

`detect()` / column "t1" run on the BLENDSHAPE scores (blinkL / blinkR). `detect_cnn()` / column "t1_cnn" run the
same rules on the logged CNN score (cnnScore = the model the debug switch chose: k9, or k5 in a k5 run), with no
left/right check (one score for both eyes) and the parameters T1_CNN, fixed before looking at any result
(close_abs = blink_k9.json's threshold 0.3154). cnnScore belongs to the centre frame of the model's window, so
its blinks are ~k/2 frames late (k9: ~0.27 s at 15 fps); a36_eval's shift search absorbs that.

The defaults are first guesses. They are tuned on recorded runs and checked on runs that were NOT used for
tuning (leave-one-run-out, then a second session); never report numbers tuned on the same run.
"""
from __future__ import annotations

import statistics
from dataclasses import dataclass


@dataclass(frozen=True)
class T1Params:
    close_abs: float = 0.30  # never below the app's own close threshold
    delta: float = 0.20  # extra closing above the rest level
    hyst: float = 0.10
    base_s: float = 2.0
    min_ms: int = 60
    max_ms: int = 500
    max_lr: float | None = 0.35  # None = no left/right check


# T1 on cnnScore: fixed in advance (2026-12-04), NOT tuned on any A36 session
T1_CNN = T1Params(close_abs=0.3154, delta=0.20, hyst=0.10, base_s=2.0, min_ms=60, max_ms=500, max_lr=None)


def _blendshape(r: dict[str, str]) -> tuple[float, float] | None:
    if r.get("blinkL", "") == "" or r.get("blinkR", "") == "":
        return None
    return float(r["blinkL"]), float(r["blinkR"])


def _cnn(r: dict[str, str]) -> tuple[float, float] | None:
    if r.get("cnnScore", "") == "":  # no score yet (window not full) or the CNN is off
        return None
    v = float(r["cnnScore"])
    return v, v


def detect(frames: list[dict[str, str]], p: T1Params = T1Params()) -> list[int]:
    """tMs of the detected blinks on the blendshape scores (at the end of each blink, like the app)."""
    return _detect(frames, p, _blendshape)


def detect_cnn(frames: list[dict[str, str]], p: T1Params = T1_CNN) -> list[int]:
    """tMs of the detected blinks on the logged CNN score (one score, no left/right check)."""
    return _detect(frames, p, _cnn)


def _detect(frames: list[dict[str, str]], p: T1Params, pick) -> list[int]:
    """Rows must be in time order. `pick(row)` -> (left, right) scores, or None when the row has none."""
    hist: list[tuple[int, float]] = []  # (tMs, score) of non-blink frames, for the rest level
    out: list[int] = []
    in_blink = False
    start_t = 0
    thr_open = 0.0
    peak_lr = 0.0
    holding = False  # a too-long closure: wait until the eyes open before looking for a new blink
    last_t = None
    for r in frames:
        t = int(r["tMs"])
        if last_t is not None and t < last_t:  # the service restarted: start fresh
            hist, in_blink, holding = [], False, False
        last_t = t
        lr = pick(r) if r.get("face") == "1" else None
        if lr is None:
            in_blink = False
            continue
        bl, br = lr
        s = (bl + br) / 2
        while hist and t - hist[0][0] > p.base_s * 1000:
            hist.pop(0)
        rest = statistics.median(v for _, v in hist) if len(hist) >= 3 else 0.0
        thr_close = max(p.close_abs, rest + p.delta)
        if holding:
            hist.append((t, s))  # the rest level follows the lowered lid
            if s < thr_close - p.hyst:  # open again, or the lid's new rest level has caught up
                holding = False
            continue
        if not in_blink:
            if s >= thr_close:
                in_blink, start_t = True, t
                thr_open = thr_close - p.hyst
                peak_lr = abs(bl - br)
            else:
                hist.append((t, s))
        else:
            peak_lr = max(peak_lr, abs(bl - br)) if s >= thr_open else peak_lr
            if s < thr_open:
                dur = t - start_t
                if p.min_ms <= dur <= p.max_ms and (p.max_lr is None or peak_lr <= p.max_lr):
                    out.append(t)
                in_blink = False
                hist.append((t, s))
            elif t - start_t > p.max_ms:
                # too long to be a blink (looking down): no blink; wait for the eyes to open, the rest level
                # follows the lid meanwhile
                in_blink, holding = False, True
                hist.append((t, s))
    return out


def as_column(frames: list[dict[str, str]], p: T1Params = T1Params(), name: str = "t1", cnn: bool = False) -> list[dict[str, str]]:
    """Copies of the rows with a 0/1 column `name` (1 on the frame where a T1 blink ends), for a36_eval.
    cnn=True runs the rules on cnnScore (detect_cnn) instead of blinkL / blinkR."""
    hits = set(detect_cnn(frames, p) if cnn else detect(frames, p))
    return [{**r, name: "1" if int(r["tMs"]) in hits else "0"} for r in frames]
