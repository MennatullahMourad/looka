"""Subject-wise train/val/test split (used first for MRL Eye).

Rule: split by SUBJECT, never by image. A person must appear in
exactly one split. The result is saved as a small JSON manifest (subject ids and
counts only - no images) so Menna and Shaimaa use the same split.

MRL file names look like:  s0037_00123_0_0_1_0_0_01.png
Only field 0 (the subject id) is used here.

Run from the repo root:
    python -m ml.common.split --data ml/data/raw/mrl/data --out ml/manifests/mrl_split.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp"}
SPLIT_NAMES = ("train", "val", "test")
DEFAULT_RATIOS = (0.70, 0.15, 0.15)
DEFAULT_SEED = 42
DEFAULT_TRIES = 5000
SUBJECT_PATTERN = re.compile(r"^s\d+$")


# ---------------------------------------------------------------- 1) read data
def subject_of(filename: str) -> str:
    """'s0037_00123_0_0_1_0_0_01.png' -> 's0037' (field 0 of the name)."""
    return Path(filename).name.split("_")[0]


def count_images_per_subject(data_dir) -> dict[str, int]:
    """Count images per subject by looking only at file names (no image is opened)."""
    counts: Counter[str] = Counter()
    for path in Path(data_dir).rglob("*"):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTS:
            counts[subject_of(path.name)] += 1
    if not counts:
        raise FileNotFoundError(f"No images found under {data_dir}")
    bad = sorted(s for s in counts if not SUBJECT_PATTERN.match(s))
    if bad:
        raise ValueError(f"Unexpected subject ids (file naming changed?): {bad[:5]}")
    return dict(sorted(counts.items()))


# ------------------------------------------------------------------- 2) split
def _subject_sizes(n: int, ratios) -> list[int]:
    """How many SUBJECTS go to each split, e.g. 37 subjects -> [26, 6, 5]."""
    if n < len(ratios):
        raise ValueError(f"Need at least {len(ratios)} subjects, got {n}")
    sizes = [round(n * r) for r in ratios[:-1]]
    sizes.append(n - sum(sizes))
    while min(sizes) < 1:  # tiny datasets only: never leave a split empty
        sizes[sizes.index(max(sizes))] -= 1
        sizes[sizes.index(min(sizes))] += 1
    return sizes


def split_subjects(counts: dict[str, int], ratios=DEFAULT_RATIOS,
                   seed: int = DEFAULT_SEED, tries: int = DEFAULT_TRIES) -> dict[str, list[str]]:
    """Split subjects (not images) into train/val/test.

    The number of subjects per split follows `ratios`. Because subjects have very
    different image counts (s0037 has 10,257 images, s0022 has 382), we shuffle
    `tries` times with a fixed seed and keep the shuffle whose IMAGE shares are
    closest to `ratios`. Same seed + same counts -> same split, every time.
    """
    if abs(sum(ratios) - 1.0) > 1e-6 or len(ratios) != len(SPLIT_NAMES):
        raise ValueError("ratios must be 3 numbers that sum to 1")
    subjects = sorted(counts)
    sizes = _subject_sizes(len(subjects), ratios)
    total = sum(counts.values())
    rng = random.Random(seed)

    best_score, best_parts = None, None
    for _ in range(tries):
        order = subjects[:]
        rng.shuffle(order)
        parts, start = [], 0
        for size in sizes:
            parts.append(order[start:start + size])
            start += size
        shares = [sum(counts[s] for s in part) / total for part in parts]
        score = sum(abs(share - r) for share, r in zip(shares, ratios))
        if best_score is None or score < best_score:
            best_score, best_parts = score, parts
    return {name: sorted(part) for name, part in zip(SPLIT_NAMES, best_parts)}


def assert_no_overlap(split: dict[str, list[str]]) -> None:
    """Raise if any subject is in more than one split (this is leakage)."""
    names = list(split)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            both = set(split[a]) & set(split[b])
            if both:
                raise ValueError(f"Leakage: {sorted(both)} are in both '{a}' and '{b}'")


# ------------------------------------------------------------ 3) save and load
def build_manifest(counts: dict[str, int], split: dict[str, list[str]],
                   ratios=DEFAULT_RATIOS, seed: int = DEFAULT_SEED) -> dict:
    assert_no_overlap(split)
    if set().union(*split.values()) != set(counts):
        raise ValueError("Split does not cover exactly the subjects in counts")
    total = sum(counts.values())
    info = {}
    for name in SPLIT_NAMES:
        n_img = sum(counts[s] for s in split[name])
        info[name] = {
            "subjects": split[name],
            "n_subjects": len(split[name]),
            "n_images": n_img,
            "image_share": round(n_img / total, 4),
        }
    key = json.dumps({n: split[n] for n in SPLIT_NAMES}, sort_keys=True).encode()
    return {
        "dataset": "mrl_eye",
        "seed": seed,
        "ratios": list(ratios),
        "n_subjects": len(counts),
        "n_images": total,
        "split_version": hashlib.sha256(key).hexdigest()[:12],
        "splits": info,
    }


def save_manifest(manifest: dict, path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def load_split(path) -> dict[str, list[str]]:
    """Read a saved manifest -> {'train': [...], 'val': [...], 'test': [...]}."""
    manifest = json.loads(Path(path).read_text(encoding="utf-8"))
    split = {name: manifest["splits"][name]["subjects"] for name in SPLIT_NAMES}
    assert_no_overlap(split)
    return split


def files_for_split(data_dir, split: dict[str, list[str]], name: str) -> list[Path]:
    """All image paths in `data_dir` whose subject belongs to split `name`."""
    wanted = set(split[name])
    return sorted(p for p in Path(data_dir).rglob("*")
                  if p.is_file() and p.suffix.lower() in IMAGE_EXTS and subject_of(p.name) in wanted)


# ------------------------------------------------------------------------ CLI
def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Subject-wise split for MRL Eye")
    ap.add_argument("--data", required=True, help="folder with the MRL images")
    ap.add_argument("--out", default="ml/manifests/mrl_split.json")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = ap.parse_args(argv)

    counts = count_images_per_subject(args.data)
    split = split_subjects(counts, seed=args.seed)
    manifest = build_manifest(counts, split, seed=args.seed)
    save_manifest(manifest, args.out)

    print(f"{manifest['n_subjects']} subjects, {manifest['n_images']} images, version {manifest['split_version']}")
    for name in SPLIT_NAMES:
        s = manifest["splits"][name]
        print(f"  {name:5s} {s['n_subjects']:3d} subjects  {s['n_images']:6d} images  ({s['image_share']:.1%})")
    print(f"Saved: {args.out}")


if __name__ == "__main__":
    main()
