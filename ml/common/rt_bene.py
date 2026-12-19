"""RT-BENE eye-patch loader: reads the patches straight from the per-subject tars.

What it gives you
  * `read_subjects(data_dir)`   the official split file as a list of `Subject`,
  * `load_patches(data_dir, folds)`   grayscale left/right eye patches + 0/1 labels for the
    subjects of the given official folds, label 0.5 already dropped.

Protocol (team decision 2026-10-23)
  * folds 0 + 1 = training, fold 2 = validation (hyperparameters, early stopping, threshold),
  * fold 3 = TEST: used only for the final report. `load_patches` refuses fold 3 unless you
    pass `allow_test=True` on purpose, so a tuning script cannot read it by accident.
  * the discarded subject (s006, fold -1) cannot be loaded at all.

Facts used (docs/DATASETS.md, checked 2026-10-21 on the real files): one label row = one frame;
the labels CSV names the LEFT patch (`left_...png`), the right patch has the same name with
`right_` and lives in the right directory of the tar; patches are 60x36 RGB; s008 has 7 patches
without a label (they are ignored); every other subject has exactly one patch per label row.

Memory: at 30x18 gray the whole used dataset (107,350 frames x 2 eyes) is about 116 MB;
at the original 60x36 gray about 464 MB. Reading is done once per call; there is no cache.

Example
    from ml.common import rt_bene
    train = rt_bene.load_patches(folds=(0, 1))
    val = rt_bene.load_patches(folds=(2,))
    train.left.shape, train.y.mean()
"""
from __future__ import annotations

import csv
import io
import tarfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image

DEFAULT_DATA = Path(__file__).resolve().parents[1] / "data" / "raw" / "rt_bene"
USED_FOLDS = (0, 1, 2, 3)
TEST_FOLD = 3
DEFAULT_SIZE = (30, 18)  # (width, height); original patches are 60x36
_BOX = getattr(Image, "Resampling", Image).BOX


@dataclass(frozen=True)
class Subject:
    sid: str          # e.g. "s003"
    labels_csv: str   # file name inside data_dir
    left_dir: str     # prefix of the left patches inside the tar
    right_dir: str    # prefix of the right patches inside the tar
    split: str        # "training" / "validation" / "discarded" as written in the official file
    fold: int         # 0..3, or -1 for the discarded subject


@dataclass
class Patches:
    left: np.ndarray      # (N, H, W) uint8 grayscale
    right: np.ndarray     # (N, H, W) uint8 grayscale, same frame order as `left`
    y: np.ndarray         # (N,) int8: 0 = open, 1 = blink
    subject: np.ndarray   # (N,) str, e.g. "s003"
    frame: np.ndarray     # (N,) str, name of the left patch = row of the labels CSV

    @property
    def n(self) -> int:
        return int(self.y.shape[0])


# ------------------------------------------------------------------ split file
def read_subjects(data_dir: str | Path = DEFAULT_DATA) -> list[Subject]:
    """Parse rt_bene_subjects.csv (columns: index, labels CSV, left dir, right dir, split, fold)."""
    path = Path(data_dir) / "rt_bene_subjects.csv"
    subjects = []
    with open(path, newline="") as fh:
        for row in csv.reader(fh):
            if len(row) < 6:
                continue
            try:
                fold = int(row[5])
            except ValueError:  # header line, if the file has one
                continue
            subjects.append(
                Subject(
                    sid=row[1].split("_")[0],
                    labels_csv=row[1],
                    left_dir=row[2],
                    right_dir=row[3],
                    split=row[4],
                    fold=fold,
                )
            )
    if not subjects:
        raise ValueError(f"no subjects found in {path}")
    return sorted(subjects, key=lambda s: s.sid)


# --------------------------------------------------------------------- loading
def _decode(png_bytes: bytes, size: tuple[int, int] | None) -> np.ndarray:
    img = Image.open(io.BytesIO(png_bytes)).convert("L")
    if size is not None and img.size != size:
        img = img.resize(size, _BOX)
    return np.asarray(img, dtype=np.uint8)


def _read_labels(path: Path) -> list[tuple[str, float]]:
    rows = []
    with open(path, newline="") as fh:
        for r in csv.reader(fh):
            if r:
                rows.append((r[0], float(r[1])))
    return rows


def _load_subject(data_dir: Path, s: Subject, size: tuple[int, int] | None):
    labels = _read_labels(data_dir / s.labels_csv)
    odd = sorted({lab for _, lab in labels} - {0.0, 0.5, 1.0})
    if odd:
        raise ValueError(f"{s.labels_csv}: unexpected label values {odd} (expected 0, 0.5, 1)")
    kept = [(frame, lab) for frame, lab in labels if lab != 0.5]
    left, right = [], []
    tar_path = data_dir / f"{s.sid}_noglasses_eyes.tar"
    with tarfile.open(tar_path) as tar:
        # one dict lookup per patch; TarFile.extractfile(name) alone would scan all members each time
        members = {m.name: m for m in tar.getmembers() if m.isfile()}
        for frame, _ in kept:
            lname = s.left_dir + frame
            rname = s.right_dir + frame.replace("left_", "right_", 1)
            for name in (lname, rname):
                if name not in members:
                    raise FileNotFoundError(f"{tar_path.name}: patch {name!r} is in the labels but not in the tar")
            left.append(_decode(tar.extractfile(members[lname]).read(), size))
            right.append(_decode(tar.extractfile(members[rname]).read(), size))
    y = np.array([int(lab) for _, lab in kept], dtype=np.int8)
    frames = np.array([frame for frame, _ in kept])
    return np.stack(left), np.stack(right), y, frames


def load_patches(
    data_dir: str | Path = DEFAULT_DATA,
    folds: Iterable[int] = (0, 1),
    *,
    size: tuple[int, int] | None = DEFAULT_SIZE,
    allow_test: bool = False,
    max_subjects_per_fold: int | None = None,
) -> Patches:
    """Grayscale eye patches of all subjects in `folds` (official RT-BENE folds), label 0.5 dropped.

    size:  (width, height) after area-averaging; None keeps the original 60x36.
    allow_test:  must be True to read fold 3 (the test fold). Use it only for the final report.
    max_subjects_per_fold:  keep only the first k subjects (by id) of each fold - for quick smoke runs.
    Subjects are returned in id order, frames in labels-CSV order.
    """
    data_dir = Path(data_dir)
    folds = tuple(sorted(set(int(f) for f in folds)))
    unknown = [f for f in folds if f not in USED_FOLDS]
    if unknown:
        raise ValueError(f"fold(s) {unknown} cannot be loaded: use folds from {USED_FOLDS} (-1 = discarded subject)")
    if TEST_FOLD in folds and not allow_test:
        raise ValueError(
            "fold 3 is the TEST fold: it is read only for the final report (PROJECT.md, 2026-10-23). "
            "Pass allow_test=True if this really is the final evaluation."
        )
    if max_subjects_per_fold is not None and max_subjects_per_fold < 1:
        raise ValueError("max_subjects_per_fold must be >= 1")

    chosen: list[Subject] = []
    all_subjects = read_subjects(data_dir)
    for fold in folds:
        in_fold = [s for s in all_subjects if s.fold == fold]
        chosen += in_fold[:max_subjects_per_fold] if max_subjects_per_fold else in_fold
    if not chosen:
        raise ValueError(f"no subjects found for folds {folds} in {data_dir / 'rt_bene_subjects.csv'}")
    chosen.sort(key=lambda s: s.sid)

    parts = [_load_subject(data_dir, s, size) for s in chosen]
    return Patches(
        left=np.concatenate([p[0] for p in parts]),
        right=np.concatenate([p[1] for p in parts]),
        y=np.concatenate([p[2] for p in parts]),
        subject=np.concatenate([np.full(len(p[2]), s.sid) for s, p in zip(chosen, parts)]),
        frame=np.concatenate([p[3] for p in parts]),
    )
