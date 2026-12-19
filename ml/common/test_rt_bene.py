"""Tests for ml/common/rt_bene.py on a small made-up dataset with the real file layout
(see ml/conftest.py). The real RT-BENE files are NOT used here.

Run from the repo root:  python -m pytest ml/common/test_rt_bene.py -v
"""
from __future__ import annotations

import numpy as np
import pytest

from ml.common import rt_bene
from ml.conftest import FAKE_SUBJECTS, build_fake_rt_bene


def _expected(truth, sids):
    """Frames and labels the loader must return for these subjects: label 0.5 dropped, CSV order."""
    frames, labels = [], []
    for sid in sorted(sids):
        for frame, lab in truth[sid]:
            if lab != 0.5:
                frames.append(frame)
                labels.append(int(lab))
    return frames, labels


def test_read_subjects_parses_the_split_file(fake_rt_bene):
    root, _ = fake_rt_bene
    subjects = rt_bene.read_subjects(root)
    assert [s.sid for s in subjects] == [sid for sid, _, _ in FAKE_SUBJECTS]
    s5 = next(s for s in subjects if s.sid == "s005")
    assert (s5.fold, s5.split) == (2, "training")
    assert s5.left_dir == "s005_noglasses/left/" and s5.right_dir == "s005_noglasses/right/"
    assert next(s for s in subjects if s.sid == "s006").fold == -1


def test_load_patches_returns_kept_frames_in_csv_order(fake_rt_bene):
    root, truth = fake_rt_bene
    p = rt_bene.load_patches(root, folds=(0, 1))
    frames, labels = _expected(truth, ["s001", "s002", "s003", "s004"])
    assert p.frame.tolist() == frames
    assert p.y.tolist() == labels
    assert set(p.y.tolist()) == {0, 1}                       # label 0.5 is gone
    assert p.n == len(labels) == 4 * 32                      # 12 blink + 20 open per subject
    assert p.subject.tolist() == [sid for sid in ("s001", "s002", "s003", "s004") for _ in range(32)]  # id order
    assert p.left.shape == p.right.shape == (p.n, 18, 30)
    assert p.left.dtype == np.uint8 and p.y.dtype == np.int8


def test_subject_array_matches_rows(fake_rt_bene):
    root, truth = fake_rt_bene
    p = rt_bene.load_patches(root, folds=(0,))
    assert p.subject[:32].tolist() == ["s001"] * 32
    assert p.subject[32:].tolist() == ["s002"] * 32


def test_original_size_is_kept_with_size_none(fake_rt_bene):
    root, _ = fake_rt_bene
    p = rt_bene.load_patches(root, folds=(2,), size=None)
    assert p.left.shape[1:] == (36, 60)


def test_left_and_right_patches_come_from_the_right_directories(fake_rt_bene):
    # the fake right eye is 15 gray levels brighter than the left one for every frame
    root, _ = fake_rt_bene
    p = rt_bene.load_patches(root, folds=(2,))
    diff = p.right.astype(float).mean(axis=(1, 2)) - p.left.astype(float).mean(axis=(1, 2))
    assert np.all(diff > 8) and np.all(diff < 22)


def test_patches_belong_to_their_labels(fake_rt_bene):
    # open frames contain a dark blob, blink frames do not -> open patches are darker on average
    root, _ = fake_rt_bene
    p = rt_bene.load_patches(root, folds=(2,))
    mean = p.left.astype(float).mean(axis=(1, 2))
    assert mean[p.y == 0].max() < mean[p.y == 1].min()


def test_unlabeled_extra_patches_are_ignored(fake_rt_bene):
    # s002's tar has one more patch pair than its CSV has rows (like s008 in the real data)
    root, truth = fake_rt_bene
    p = rt_bene.load_patches(root, folds=(0,))
    assert (p.subject == "s002").sum() == 32


def test_test_fold_is_refused_unless_allowed(fake_rt_bene):
    root, _ = fake_rt_bene
    with pytest.raises(ValueError, match="TEST fold"):
        rt_bene.load_patches(root, folds=(3,))
    with pytest.raises(ValueError, match="TEST fold"):
        rt_bene.load_patches(root, folds=(0, 1, 2, 3))
    p = rt_bene.load_patches(root, folds=(3,), allow_test=True)
    assert set(p.subject.tolist()) == {"s000"}


def test_discarded_and_unknown_folds_are_refused(fake_rt_bene):
    root, _ = fake_rt_bene
    for bad in (-1, 4, 7):
        with pytest.raises(ValueError, match="cannot be loaded"):
            rt_bene.load_patches(root, folds=(0, bad), allow_test=True)


def test_max_subjects_per_fold(fake_rt_bene):
    root, _ = fake_rt_bene
    p = rt_bene.load_patches(root, folds=(0, 1), max_subjects_per_fold=1)
    assert sorted(set(p.subject.tolist())) == ["s001", "s003"]
    with pytest.raises(ValueError):
        rt_bene.load_patches(root, folds=(0,), max_subjects_per_fold=0)


def test_missing_patch_is_a_clear_error(tmp_path):
    build_fake_rt_bene(tmp_path, drop_patch=("s005", 10))     # frame 10 is open (10 % 10 = 0)
    with pytest.raises(FileNotFoundError, match="right_000010_rgb.png"):
        rt_bene.load_patches(tmp_path, folds=(2,))


def test_unexpected_label_value_is_a_clear_error(tmp_path):
    build_fake_rt_bene(tmp_path, odd_label_for="s005")
    with pytest.raises(ValueError, match="0.3"):
        rt_bene.load_patches(tmp_path, folds=(2,))


def test_split_file_with_header_line_is_accepted(fake_rt_bene):
    root, _ = fake_rt_bene
    path = root / "rt_bene_subjects.csv"
    path.write_text("index,labels,left,right,split,fold\n" + path.read_text())
    assert len(rt_bene.read_subjects(root)) == len(FAKE_SUBJECTS)
