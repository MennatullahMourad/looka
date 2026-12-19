"""Shared pytest fixtures for ml/.

`fake_rt_bene` builds a tiny RT-BENE-shaped dataset (same file layout as the real download:
rt_bene_subjects.csv, sXXX_blink_labels.csv, sXXX_noglasses_eyes.tar with left/right PNG patches)
so the loader and the baselines can be tested without the real 937 MB data. The pictures are
made-up blobs, not eyes: they only differ in brightness between open and closed.
"""
from __future__ import annotations

import csv
import io
import tarfile

import numpy as np
import pytest
from PIL import Image, ImageDraw

# (subject, split, fold) - same shape as the official file: 0-2 training, 3 validation, -1 discarded
FAKE_SUBJECTS = [
    ("s000", "validation", 3),
    ("s001", "training", 0),
    ("s002", "training", 0),
    ("s003", "training", 1),
    ("s004", "training", 1),
    ("s005", "training", 2),
    ("s006", "discarded", -1),
]
FRAMES_PER_SUBJECT = 40


def _label(i: int) -> float:
    """Per 10 frames: 3 blink (3,4,5), 2 uncertain (2,6), 5 open -> 12 / 8 / 20 per 40 frames."""
    k = i % 10
    if k in (3, 4, 5):
        return 1.0
    if k in (2, 6):
        return 0.5
    return 0.0


def _patch_png(rng, label: float, brightness: float, eye_offset: float) -> bytes:
    img = Image.new("RGB", (60, 36), (int(brightness + eye_offset),) * 3)
    if label == 0.0:  # open: dark blob in the middle
        ImageDraw.Draw(img).ellipse((22, 8, 38, 28), fill=(40, 40, 40))
    arr = np.asarray(img).astype(np.int16) + rng.integers(-6, 7, size=(36, 60, 3))
    out = io.BytesIO()
    Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).save(out, format="PNG")
    return out.getvalue()


def _add(tar: tarfile.TarFile, name: str, data: bytes) -> None:
    info = tarfile.TarInfo(name)
    info.size = len(data)
    tar.addfile(info, io.BytesIO(data))


def build_fake_rt_bene(root, *, extra_unlabeled_for="s002", drop_patch=None, odd_label_for=None):
    """Write the fake dataset into `root`. Returns {sid: [(frame, label), ...]} as written to the CSVs.

    extra_unlabeled_for: that subject's tar gets one more patch pair without a label (like s008).
    drop_patch: (sid, frame_index) - leave that RIGHT patch out of the tar (to test the error).
    odd_label_for: that subject's CSV gets one label of 0.3 (to test the error).
    """
    rng = np.random.default_rng(0)
    truth: dict[str, list[tuple[str, float]]] = {}
    with open(root / "rt_bene_subjects.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        for idx, (sid, split, fold) in enumerate(FAKE_SUBJECTS):
            w.writerow([idx, f"{sid}_blink_labels.csv", f"{sid}_noglasses/left/", f"{sid}_noglasses/right/", split, fold])
    for k, (sid, _, _) in enumerate(FAKE_SUBJECTS):
        brightness = 170 + 6 * k  # every subject has its own lighting
        rows = []
        n = FRAMES_PER_SUBJECT + (1 if sid == extra_unlabeled_for else 0)
        with tarfile.open(root / f"{sid}_noglasses_eyes.tar", "w") as tar:
            for i in range(n):
                lab = _label(i) if i < FRAMES_PER_SUBJECT else 0.0
                left_name = f"left_{i:06d}_rgb.png"
                right_name = f"right_{i:06d}_rgb.png"
                _add(tar, f"{sid}_noglasses/left/{left_name}", _patch_png(rng, lab, brightness, 0.0))
                if drop_patch != (sid, i):
                    _add(tar, f"{sid}_noglasses/right/{right_name}", _patch_png(rng, lab, brightness, 15.0))
                if i < FRAMES_PER_SUBJECT:
                    if odd_label_for == sid and i == 7:
                        lab = 0.3
                    rows.append((left_name, lab))
        with open(root / f"{sid}_blink_labels.csv", "w", newline="") as fh:
            csv.writer(fh).writerows(rows)
        truth[sid] = rows
    return truth


@pytest.fixture
def fake_rt_bene(tmp_path):
    """(data_dir, truth) - see build_fake_rt_bene."""
    return tmp_path, build_fake_rt_bene(tmp_path)
