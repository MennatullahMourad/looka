"""MPEblink processed clips (Colab output on Drive) -> arrays for training and evaluation.

Input: the per-clip files `frames/<split>/<id>.npz` written by ml/notebooks/prepare_mpeblink_colab.ipynb
(RGB 60x36 patches for status-0 rows, found through the `img` column; DATASETS.md has the format).

What it gives
  * `load_split(frames_dir, split)`: only status-0 rows (MediaPipe found the labelled face), gray
    patches converted exactly like the RT-BENE loader (PIL "L"), plus the columns the comparison
    needs. Rows are sorted by (clip, person, frame), so the order is fixed and reproducible.
  * `neighbor_index(rows, k)`: for a temporal model, the indices of the k frames centred on each row
    (k odd). Neighbours come from the same clip and person and the same run of consecutive frames;
    at the edge of a run (start / end of a clip, or a frame where MediaPipe lost the face) the
    nearest frame of the run is repeated. So a window never mixes two people or jumps over a gap.

Why the temporal option: the visual check (2026-11-03) showed eyes looking DOWN in "open" rows that
look like closed eyes in one frame; a blink is a fast close-open over a few frames, looking down is
not. Seeing neighbours lets a model tell them apart.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

_BOX = getattr(Image, "Resampling", Image).BOX


def to_gray(rgb: np.ndarray, size: tuple[int, int] = (60, 36)) -> np.ndarray:
    """(N,H,W,3) uint8 RGB -> (N,h,w) uint8 gray like rt_bene._decode; size = (width, height)."""
    out = np.empty((len(rgb), size[1], size[0]), np.uint8)
    for i, patch in enumerate(rgb):
        img = Image.fromarray(patch, "RGB").convert("L")
        if img.size != tuple(size):
            img = img.resize(tuple(size), _BOX)
        out[i] = np.asarray(img, dtype=np.uint8)
    return out


def load_clip(z, split: str, clip: str, size: tuple[int, int] = (60, 36), patches: bool = True) -> dict[str, np.ndarray]:
    ok = z["status"] == 0
    img = z["img"][ok]
    if (img < 0).any():
        raise ValueError(f"{split}/{clip}: a status-0 row has no patch")
    n = int(ok.sum())
    out = {
        "split": np.full(n, split), "clip": np.full(n, f"{split}/{clip}"),
        "person": z["person"][ok].astype(np.int32), "frame": z["frame"][ok].astype(np.int32),
        "blink": z["blink"][ok].astype(np.int8),
        "bs_left": z["bs_blink_left"][ok], "bs_right": z["bs_blink_right"][ok],
        "eye_w_min": np.minimum(z["eye_w_left"][ok], z["eye_w_right"][ok]).astype(np.float32),
    }
    if patches:  # skip the slow image decoding when only the scores are needed
        out["patches"] = np.stack([to_gray(z["left"][img], size), to_gray(z["right"][img], size)], axis=1)
    return out


def load_split(frames_dir: str | Path, split: str, size: tuple[int, int] = (60, 36), max_clips: int | None = None,
               log=print, patches: bool = True) -> dict[str, np.ndarray]:
    files = sorted(Path(frames_dir, split).glob("*.npz"), key=lambda p: (len(p.stem), p.stem))
    if max_clips:
        files = files[:max_clips]
    if not files:
        raise FileNotFoundError(f"no clip files in {Path(frames_dir, split)}")
    parts = []
    for k, fp in enumerate(files, 1):
        with np.load(fp) as z:
            parts.append(load_clip(z, split, fp.stem, size, patches))
        if k % 50 == 0:
            log(f"  {split}: {k}/{len(files)} clips")
    out = {key: np.concatenate([p[key] for p in parts]) for key in parts[0]}
    order = np.lexsort((out["frame"], out["person"], out["clip"]))
    return {k: v[order] for k, v in out.items()}


def load_fps(path: str | Path) -> dict[str, float]:
    """{clip: fps} from mediapipe_scores.npz (clip = "<split>/<id>"); only val and test clips are in it."""
    with np.load(path, allow_pickle=False) as z:
        if "fps_clip" not in z or "fps_value" not in z:
            raise ValueError(f"{path} has no fps columns")
        return {str(c): float(v) for c, v in zip(z["fps_clip"], z["fps_value"]) if v > 0}


def thin_to_fps(rows: dict[str, np.ndarray], fps: dict[str, float], target: float) -> dict[str, np.ndarray]:
    """Keep the frames a camera running at `target` fps would see, per clip.

    Sample k (time k / target s) takes the source frame round(k * fps / target). Kept rows get
    `frame` = k (so consecutive samples are consecutive numbers and neighbor_index / event code work
    unchanged) and `frame_orig` = the source frame. A sample whose source frame is not a status-0 row
    is simply missing -> a gap, as when the phone loses the face. Clips at <= target fps are kept whole.
    Rows must be sorted by (clip, person, frame); the output keeps that order.
    """
    if target <= 0:
        raise ValueError("target fps must be > 0")
    clips = np.unique(rows["clip"])
    missing = [str(c) for c in clips if str(c) not in fps]
    if missing:
        raise ValueError(f"no fps for {len(missing)} clips, e.g. {missing[:3]}")
    keep = np.zeros(len(rows["frame"]), bool)
    new_frame = np.zeros(len(rows["frame"]), np.int32)
    for c in clips:
        idx = np.flatnonzero(rows["clip"] == c)
        f = fps[str(c)]
        frames = rows["frame"][idx].astype(np.int64)
        if f <= target:
            keep[idx], new_frame[idx] = True, frames
            continue
        k_max = int(np.floor(frames.max() * target / f)) + 1
        src = np.rint(np.arange(k_max + 1) * f / target).astype(np.int64)  # strictly increasing
        pos = np.searchsorted(src, frames)
        hit = (pos < len(src)) & (src[np.minimum(pos, len(src) - 1)] == frames)
        keep[idx[hit]] = True
        new_frame[idx[hit]] = pos[hit]
    out = {k: v[keep] for k, v in rows.items()}
    out["frame_orig"] = rows["frame"][keep].astype(np.int32)
    out["frame"] = new_frame[keep]
    return out


def neighbor_index(rows: dict[str, np.ndarray], k: int) -> np.ndarray:
    """(N, k) row indices of the k frames centred on each row (k odd), clamped inside each run of
    consecutive frames of one (clip, person). Rows must be sorted by (clip, person, frame)."""
    if k < 1 or k % 2 == 0:
        raise ValueError("k must be an odd number >= 1")
    clip, person, frame = rows["clip"], rows["person"], rows["frame"]
    n = len(frame)
    if n == 0:
        return np.zeros((0, k), np.int64)
    new_run = np.ones(n, bool)
    new_run[1:] = (clip[1:] != clip[:-1]) | (person[1:] != person[:-1]) | (frame[1:] != frame[:-1] + 1)
    if (new_run[1:] == False).any():  # noqa: E712 - check sortedness inside runs
        same = ~new_run[1:]
        if (frame[1:][same] <= frame[:-1][same]).any():
            raise ValueError("rows are not sorted by (clip, person, frame)")
    run_id = np.cumsum(new_run) - 1
    starts = np.flatnonzero(new_run)
    ends = np.r_[starts[1:], n] - 1
    idx = np.arange(n)[:, None] + np.arange(-(k // 2), k // 2 + 1)[None, :]
    return np.clip(idx, starts[run_id][:, None], ends[run_id][:, None]).astype(np.int64)
