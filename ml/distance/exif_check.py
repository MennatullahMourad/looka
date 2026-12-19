r"""dist-003 step 2: EXIF check of the photo sets (numbers only; the image is never shown or saved).

Per photo prints: id, width, height, FocalLengthIn35mmFilm, FocalLength, Orientation, sha256 (first 16).
Exits with code 1 (rule 3: stop) if any photo lacks FocalLengthIn35mmFilm, has Orientation != 1,
or one person's photos differ in size / f35 (face_measures.exif_problems).

Usage (D:\looka-venv, from the repo root):
    python -m ml.distance.exif_check --config ml/distance/dist003_config.json
"""
from __future__ import annotations

import hashlib
import json
import sys

from ml.distance.face_measures import exif_problems, photo_id
from ml.distance.photo_ruler_check import list_photos

EXIF_IFD = 0x8769
TAG_ORIENTATION = 0x0112
TAG_FOCAL = 0x920A
TAG_F35 = 0xA405


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_exif(path: str) -> dict:
    """Size and the three tags. Pixels are not decoded beyond what Pillow needs for the header."""
    from PIL import Image

    with Image.open(path) as im:
        raw_w, raw_h = im.size
        exif = im.getexif()
        sub = exif.get_ifd(EXIF_IFD)
    orientation = exif.get(TAG_ORIENTATION)
    # MediaPipe create_from_file and OpenCV imdecode apply the EXIF rotation, so the measured
    # image is upright: swap the stored size for Orientation 5, 6, 7, 8 (dist-003c).
    w, h = (raw_h, raw_w) if orientation in (5, 6, 7, 8) else (raw_w, raw_h)
    f35 = sub.get(TAG_F35)
    focal = sub.get(TAG_FOCAL)
    return {
        "width": w, "height": h, "raw_width": raw_w, "raw_height": raw_h,
        "f35": float(f35) if f35 else None,
        "focal_mm": float(focal) if focal else None,
        "orientation": orientation,
        "sha256": sha256_file(path),
    }


def collect(cfg: dict) -> list[dict]:
    records = []
    for person, p in cfg["persons"].items():
        for path in list_photos(p["dir"]):
            records.append({"id": photo_id(person, path), "path": path, **read_exif(path)})
    return records


def main(argv=None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="EXIF check for dist-003 (numbers only)")
    ap.add_argument("--config", required=True)
    args = ap.parse_args(argv)
    with open(args.config, encoding="utf-8") as f:
        cfg = json.load(f)
    records = collect(cfg)
    print("id\twidth\theight\tf35_mm\tfocal_mm\torientation\tsha256_16")
    for r in records:
        print(f"{r['id']}\t{r['width']}\t{r['height']}\t{r['f35']}\t{r['focal_mm']}\t"
              f"{r['orientation']}\t{r['sha256'][:16]}")
    problems = exif_problems(records)
    if not records:
        problems.append("no photos found")
    if problems:
        print("STOP (rule 3):")
        for p in problems:
            print("  -", p)
        return 1
    print("EXIF OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
