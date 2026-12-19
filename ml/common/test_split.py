"""Tests for ml/common/split.py. Run from the repo root:  python -m pytest ml/common/test_split.py -v"""
import json
import random

import pytest

from ml.common import split as sp


def fake_counts(n=37, seed=0):
    """Uneven image counts like MRL (one huge subject, one tiny one)."""
    rng = random.Random(seed)
    counts = {f"s{i:04d}": rng.randint(400, 3500) for i in range(1, n + 1)}
    counts["s0037"] = 10257
    counts["s0022"] = 382
    return counts


def test_subject_of():
    assert sp.subject_of("s0037_00123_0_0_1_0_0_01.png") == "s0037"
    assert sp.subject_of("some/folder/s0001_5_0_1_1_0_1_02.png") == "s0001"


def test_no_subject_in_two_splits():
    split = sp.split_subjects(fake_counts())
    sp.assert_no_overlap(split)  # must not raise
    all_subjects = [s for part in split.values() for s in part]
    assert len(all_subjects) == len(set(all_subjects)) == 37


def test_subject_numbers_follow_70_15_15():
    split = sp.split_subjects(fake_counts())
    assert [len(split[n]) for n in sp.SPLIT_NAMES] == [26, 6, 5]


def test_same_seed_same_split_different_seed_different_split():
    counts = fake_counts()
    assert sp.split_subjects(counts, seed=1) == sp.split_subjects(counts, seed=1)
    assert sp.split_subjects(counts, seed=1) != sp.split_subjects(counts, seed=2)


def test_image_shares_are_reasonably_close_to_ratios():
    counts = fake_counts()
    split = sp.split_subjects(counts)
    total = sum(counts.values())
    for name, ratio in zip(sp.SPLIT_NAMES, sp.DEFAULT_RATIOS):
        share = sum(counts[s] for s in split[name]) / total
        assert abs(share - ratio) < 0.05, (name, share)


def test_overlap_is_detected():
    with pytest.raises(ValueError):
        sp.assert_no_overlap({"train": ["s0001", "s0002"], "val": ["s0002"], "test": ["s0003"]})


def test_save_and_load_roundtrip(tmp_path):
    counts = fake_counts()
    split = sp.split_subjects(counts)
    path = tmp_path / "mrl_split.json"
    sp.save_manifest(sp.build_manifest(counts, split), path)
    assert sp.load_split(path) == split
    assert json.loads(path.read_text(encoding="utf-8"))["n_images"] == sum(counts.values())


def test_load_split_rejects_leaky_file(tmp_path):
    bad = {"splits": {"train": {"subjects": ["s0001"]}, "val": {"subjects": ["s0001"]}, "test": {"subjects": ["s0002"]}}}
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError):
        sp.load_split(path)


def test_count_images_from_folder(tmp_path):
    (tmp_path / "sub").mkdir()
    for name in ["s0001_1_0_0_1_0_0_01.png", "s0001_2_0_0_1_0_0_01.png", "s0002_1_0_0_0_0_0_01.png"]:
        (tmp_path / "sub" / name).write_bytes(b"x")
    (tmp_path / "notes.txt").write_text("not an image")
    assert sp.count_images_per_subject(tmp_path) == {"s0001": 2, "s0002": 1}


def test_unexpected_file_names_are_refused(tmp_path):
    (tmp_path / "weird.png").write_bytes(b"x")
    with pytest.raises(ValueError):
        sp.count_images_per_subject(tmp_path)


def test_files_for_split_never_mixes_subjects(tmp_path):
    for s in ["s0001", "s0002", "s0003"]:
        for i in range(2):
            (tmp_path / f"{s}_{i}_0_0_1_0_0_01.png").write_bytes(b"x")
    split = {"train": ["s0001", "s0002"], "val": ["s0003"], "test": []}
    train = sp.files_for_split(tmp_path, split, "train")
    assert {sp.subject_of(p.name) for p in train} == {"s0001", "s0002"}
    assert len(train) == 4
