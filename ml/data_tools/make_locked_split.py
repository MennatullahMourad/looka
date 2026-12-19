r"""Lock a test set for a quality_check_real person folder: 10 photos per class, seed 0.

For PERSON_DIR with sub-folders ok/ dark/ blurry/, picks N_PER_CLASS = 10 photos per class with
random.Random(SEED = 0) from the name-sorted file list, and writes ONLY FILE NAMES to
ml/manifests/quality_real_split.json under the folder's name (e.g. "sister_s2"):

    {"seed": 0, "n_per_class": 10, "classes": ["ok", "dark", "blurry"],
     "sets": {"sister_s2": {"locked": {"ok": [...], "dark": [...], "blurry": [...]},
                            "pool_size": {"ok": 15, ...}}}}

"Locked" = the final test set: explorations (ml/quality/explore_face_blur.py) skip these files
by default. Rules:
  - refuses if a class has fewer than 10 photos; warns if a class has nothing left outside the lock;
  - an entry, once written, is never changed: re-running gives "already locked" when the choice
    is the same, and REFUSES when it would differ (e.g. photos were added) -> make a new folder
    (new session) instead of re-drawing the lock;
  - never moves, copies or opens a photo; only lists file names.
Seed and N are fixed constants on purpose (no command-line option), so nobody re-rolls the lock.

Usage:
    python -m ml.data_tools.make_locked_split ml/data/quality_check_real/<person>       (writes)
    python -m ml.data_tools.make_locked_split ml/data/quality_check_real/<person> --dry-run
"""
from __future__ import annotations

import json
import os
import random

SEED = 0
N_PER_CLASS = 10
CLASSES = ("ok", "dark", "blurry")
PHOTO_EXTS = (".jpg", ".jpeg", ".png")
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_MANIFEST = os.path.join(REPO, "ml", "manifests", "quality_real_split.json")


class SplitError(Exception):
    pass


def class_files(person_dir: str, label: str) -> list[str]:
    d = os.path.join(person_dir, label)
    if not os.path.isdir(d):
        raise SplitError(f"missing class folder: {d}")
    return sorted(f for f in os.listdir(d)
                  if f.lower().endswith(PHOTO_EXTS) and os.path.isfile(os.path.join(d, f)))


def pick_locked(files_by_class: dict[str, list[str]], n: int = N_PER_CLASS, seed: int = SEED) -> dict:
    """Pure part. One Random(seed) per class, on the name-sorted list -> same choice on every laptop."""
    locked, short = {}, []
    for label in CLASSES:
        files = sorted(files_by_class[label])
        if len(files) < n:
            short.append(f"{label}: {len(files)}")
            continue
        locked[label] = sorted(random.Random(seed).sample(files, n))
    if short:
        raise SplitError(f"need at least {n} photos per class, have {', '.join(short)} -> nothing written")
    return locked


def load_manifest(path: str) -> dict:
    if not os.path.exists(path):
        return {"seed": SEED, "n_per_class": N_PER_CLASS, "classes": list(CLASSES), "sets": {}}
    with open(path, encoding="utf-8") as f:
        m = json.load(f)
    if m.get("seed") != SEED or m.get("n_per_class") != N_PER_CLASS:
        raise SplitError(f"{path} was made with seed {m.get('seed')} / n {m.get('n_per_class')}, "
                         f"this script uses {SEED} / {N_PER_CLASS}")
    return m


def locked_files(manifest_path: str, person: str) -> dict[str, set[str]] | None:
    """For readers (explore_face_blur): {label: set of locked file names}, or None if no entry."""
    if not os.path.exists(manifest_path):
        return None
    with open(manifest_path, encoding="utf-8") as f:
        entry = json.load(f).get("sets", {}).get(person)
    if entry is None:
        return None
    return {label: set(names) for label, names in entry["locked"].items()}


def lock(person_dir: str, manifest_path: str = DEFAULT_MANIFEST, write: bool = True) -> tuple[str, dict]:
    """Returns (status, entry); status is 'written', 'already locked' or 'dry run'."""
    person = os.path.basename(os.path.normpath(person_dir))
    files = {label: class_files(person_dir, label) for label in CLASSES}
    entry = {"locked": pick_locked(files), "pool_size": {k: len(v) for k, v in files.items()}}
    m = load_manifest(manifest_path)
    old = m["sets"].get(person)
    if old is not None:
        if old["locked"] == entry["locked"]:
            return "already locked", old
        raise SplitError(f"{person} is already locked in {manifest_path} with a different choice "
                         f"(photos added or removed?). The lock is not changed; use a new folder.")
    if not write:
        return "dry run", entry
    m["sets"][person] = entry
    os.makedirs(os.path.dirname(manifest_path), exist_ok=True)
    tmp = manifest_path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(m, f, indent=2, ensure_ascii=False, sort_keys=True)
        f.write("\n")
    os.replace(tmp, manifest_path)
    return "written", entry


def main(argv=None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="lock 10 photos per class (seed 0) as the quality test set")
    ap.add_argument("person_dir", help="quality_check_real/<person> with ok/ dark/ blurry/")
    ap.add_argument("--manifest", default=DEFAULT_MANIFEST)
    ap.add_argument("--dry-run", action="store_true", help="print the choice, write nothing")
    args = ap.parse_args(argv)
    try:
        status, entry = lock(args.person_dir, args.manifest, write=not args.dry_run)
    except SplitError as e:
        print(f"REFUSED: {e}")
        return 2
    person = os.path.basename(os.path.normpath(args.person_dir))
    print(f"{person}: {status} ({args.manifest})")
    for label in CLASSES:
        left = entry["pool_size"][label] - len(entry["locked"][label])
        print(f"  {label}: locked {len(entry['locked'][label])} of {entry['pool_size'][label]}, "
              f"{left} left for exploration")
        if left == 0:
            print(f"  WARNING: no {label} photo left outside the locked set")
        for f in entry["locked"][label]:
            print(f"    {f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
