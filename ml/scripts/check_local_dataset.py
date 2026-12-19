"""Check a dataset downloaded by hand into ml/data/raw/<name>/: manifest + image counts.

For datasets without a download API (CEW on Google Drive, MRL Eye), the files are
downloaded in the browser and extracted with 7-Zip into ml/data/raw/<name>/.

- Manifest: every file directly in the dataset folder (the downloaded archives),
  with size and sha256 -> MANIFEST.csv next to the data and ml/manifests/<name>.csv.
- Stats: images in all subfolders (the extracted files), counted per folder
  (= class for folder-labelled datasets) -> STATS.json next to the data.
- --name-field N also counts the values of field N of the file name split by "_".
  What a field means must be checked on the dataset page first.

Data stays local (ml/data/ is gitignored); only the manifest is meant for git.

Usage:  python ml/scripts/check_local_dataset.py cew
        python ml/scripts/check_local_dataset.py mrl --name-field 4
"""
import argparse
import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ML_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = ML_DIR / "data" / "raw"
MANIFEST_DIR = ML_DIR / "manifests"
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tif", ".tiff", ".pgm", ".ppm"}
OWN_FILES = {"MANIFEST.csv", "STATS.json"}
CHUNK = 1 << 20  # 1 MB


def sha256_of(path):
    sha = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(CHUNK), b""):
            sha.update(block)
    return sha.hexdigest()


def write_manifest(data_dir, name):
    files = sorted(p for p in data_dir.iterdir() if p.is_file() and p.name not in OWN_FILES)
    rows = [{"name": p.name, "size": p.stat().st_size, "sha256": sha256_of(p)} for p in files]
    if not rows:
        return rows  # keep an existing manifest (archives may have been moved away after extraction)
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    for out in (data_dir / "MANIFEST.csv", MANIFEST_DIR / f"{name}.csv"):
        with open(out, "w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=["name", "size", "sha256"])
            writer.writeheader()
            writer.writerows(rows)
    for r in rows:
        print(f"  {r['name']}  {r['size']:,} bytes  sha256 {r['sha256']}")
    return rows


def count_images(data_dir, name_fields):
    per_folder, per_field = Counter(), defaultdict(Counter)
    empty, short_names = [], 0
    for p in data_dir.rglob("*"):
        if not p.is_file() or p.parent == data_dir or p.suffix.lower() not in IMAGE_EXT:
            continue
        per_folder[p.parent.relative_to(data_dir).as_posix()] += 1
        if p.stat().st_size == 0:
            empty.append(p.relative_to(data_dir).as_posix())
        parts = p.stem.split("_")
        for n in name_fields:
            if n < len(parts):
                per_field[n][parts[n]] += 1
            else:
                short_names += 1
    return per_folder, per_field, empty, short_names


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("name", help="dataset folder name under ml/data/raw/, e.g. cew or mrl")
    parser.add_argument("--data", type=Path, help="dataset folder (default: ml/data/raw/<name>)")
    parser.add_argument("--name-field", type=int, action="append", default=[],
                        help="count values of this 0-based '_' field of the file name (repeatable)")
    args = parser.parse_args()
    data_dir = args.data or RAW_DIR / args.name
    if not data_dir.is_dir():
        sys.exit(f"Folder not found: {data_dir}")

    print(f"Manifest of downloaded files in {data_dir}:")
    rows = write_manifest(data_dir, args.name)
    if not rows:
        print("  (no files yet)")

    per_folder, per_field, empty, short_names = count_images(data_dir, args.name_field)
    total = sum(per_folder.values())
    print(f"\nImages in subfolders: {total:,}")
    for folder, n in sorted(per_folder.items()):
        print(f"  {folder}: {n:,}")
    for field, counts in sorted(per_field.items()):
        print(f"\nFile-name field {field}: " + ", ".join(f"{v}={n:,}" for v, n in sorted(counts.items())))
    if short_names:
        print(f"\nWARNING: {short_names:,} field lookups skipped (file name has too few '_' fields)")
    if empty:
        print(f"WARNING: {len(empty)} empty image files, e.g. {empty[0]}")

    stats = {
        "dataset": args.name,
        "downloaded_files": rows,
        "images_total": total,
        "images_per_folder": dict(sorted(per_folder.items())),
        "name_fields": {str(f): dict(sorted(c.items())) for f, c in sorted(per_field.items())},
        "empty_images": empty,
    }
    with open(data_dir / "STATS.json", "w") as fh:
        json.dump(stats, fh, indent=2)
    if rows:
        print(f"\nWrote {data_dir / 'MANIFEST.csv'} and {MANIFEST_DIR / (args.name + '.csv')}")
    print(f"Wrote {data_dir / 'STATS.json'}")


if __name__ == "__main__":
    main()
