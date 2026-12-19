r"""Rename phone photos (named by timestamp) to planned names, in capture order.

The plan file lists the intended names in the order the photos were TAKEN, one per line, without
extension (blank lines and lines starting with # are ignored), e.g.
    # sister_s2, ruler camera -> eye
    d20_01
    d20_02
    d25_01
Each photo keeps its own extension (d20_01.jpg). Capture order:
  --order exif  (default) EXIF DateTimeOriginal (+ SubSecTimeOriginal when the phone writes it);
                refuses if any photo has no EXIF time (e.g. WhatsApp copies) -> use --order mtime.
  --order mtime file modification time. Copying via USB / cloud can change it: check the dry run.
Ties (two photos with the same time) are ordered by file name and listed as a WARNING; --apply
refuses while there are ties unless --allow-ties is given.

Safety:
  - DRY RUN by default: prints old name -> new name, changes nothing. Only --apply renames.
  - refuses if the number of photos in the folder differs from the number of names in the plan;
  - refuses on repeated plan names, names with path separators, or a target that already exists;
  - renames only inside the given folder; never copies, opens for writing, or deletes a photo.
Photos = .jpg / .jpeg / .png (any case); other files are listed and left alone.

Usage:
    python -m ml.data_tools.rename_by_plan FOLDER PLAN.txt               (dry run)
    python -m ml.data_tools.rename_by_plan FOLDER PLAN.txt --apply
"""
from __future__ import annotations

import datetime as dt
import os
import re

PHOTO_EXTS = (".jpg", ".jpeg", ".png")
_BAD_NAME = re.compile(r"[\\/:*?\"<>|]")


class PlanError(Exception):
    """Raised when the rename must not go ahead."""


def read_plan(path: str) -> list[str]:
    with open(path, encoding="utf-8") as f:
        names = [ln.strip() for ln in f]
    names = [n for n in names if n and not n.startswith("#")]
    if not names:
        raise PlanError("the plan has no names")
    bad = [n for n in names if _BAD_NAME.search(n) or n in (".", "..")]
    if bad:
        raise PlanError(f"plan names must be plain file names without path or special characters: {bad}")
    lower = [n.lower() for n in names]  # Windows file names are case-insensitive
    dup = sorted({n for n in names if lower.count(n.lower()) > 1})
    if dup:
        raise PlanError(f"repeated names in the plan: {dup}")
    return names


def list_photos(folder: str) -> tuple[list[str], list[str]]:
    """(photo file names, other file names), both sorted by name."""
    photos, other = [], []
    for f in sorted(os.listdir(folder)):
        if os.path.isfile(os.path.join(folder, f)):
            (photos if f.lower().endswith(PHOTO_EXTS) else other).append(f)
    return photos, other


def exif_time(path: str) -> dt.datetime | None:
    """DateTimeOriginal (+ sub-seconds) from EXIF, or None. Reads metadata only."""
    from PIL import Image
    with Image.open(path) as im:
        sub = im.getexif().get_ifd(0x8769)
    raw = sub.get(0x9003)  # DateTimeOriginal "YYYY:MM:DD HH:MM:SS"
    if not raw:
        return None
    try:
        t = dt.datetime.strptime(str(raw).strip(), "%Y:%m:%d %H:%M:%S")
    except ValueError:
        return None
    ss = str(sub.get(0x9291) or "").strip()  # SubSecTimeOriginal, e.g. "123"
    if ss.isdigit():
        t += dt.timedelta(seconds=float("0." + ss))
    return t


def capture_times(folder: str, photos: list[str], order: str) -> dict[str, float]:
    times = {}
    if order == "mtime":
        for f in photos:
            times[f] = os.stat(os.path.join(folder, f)).st_mtime
        return times
    missing = []
    for f in photos:
        t = exif_time(os.path.join(folder, f))
        if t is None:
            missing.append(f)
        else:
            times[f] = t.timestamp()
    if missing:
        raise PlanError(f"{len(missing)} photo(s) have no EXIF capture time (e.g. WhatsApp copies): "
                        f"{missing[:5]}{' ...' if len(missing) > 5 else ''} -> use --order mtime and check it")
    return times


def make_plan(folder: str, names: list[str], times: dict[str, float]) -> tuple[list[tuple[str, str]], list[list[str]]]:
    """Pure part. Returns ([(old, new)], ties) with photos sorted by (time, file name)."""
    photos = sorted(times, key=lambda f: (times[f], f))
    if len(photos) != len(names):
        raise PlanError(f"{len(photos)} photos in the folder but {len(names)} names in the plan -> nothing renamed")
    pairs = [(old, name + _ext(old)) for old, name in zip(photos, names)]

    by_time: dict[float, list[str]] = {}
    for f in photos:
        by_time.setdefault(times[f], []).append(f)
    ties = [fs for fs in by_time.values() if len(fs) > 1]

    existing = {f.lower() for f in os.listdir(folder)}
    olds = {o.lower() for o, _ in pairs}
    clash = [n for o, n in pairs if n.lower() != o.lower() and n.lower() in existing]
    if clash:
        hint = " (some targets are photos of this set: folder already partly renamed?)" \
            if any(c.lower() in olds for c in clash) else ""
        raise PlanError(f"target name(s) already exist in the folder: {clash}{hint}")
    return pairs, ties


def _ext(name: str) -> str:
    """Original extension, kept as is; a double one like '.jpg.jpeg' keeps only the last part."""
    return os.path.splitext(name)[1]


def apply_plan(folder: str, pairs: list[tuple[str, str]]) -> int:
    n = 0
    for old, new in pairs:
        if old == new:
            continue
        src, dst = os.path.join(folder, old), os.path.join(folder, new)
        if os.path.exists(dst) and old.lower() != new.lower():
            raise PlanError(f"{new} appeared while renaming; stopped after {n} renames")
        os.rename(src, dst)
        n += 1
    return n


def main(argv=None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="rename timestamp-named photos to plan names (dry run by default)")
    ap.add_argument("folder")
    ap.add_argument("plan", help="text file: one planned name per line, in capture order")
    ap.add_argument("--order", choices=("exif", "mtime"), default="exif")
    ap.add_argument("--apply", action="store_true", help="really rename (default: dry run)")
    ap.add_argument("--allow-ties", action="store_true", help="allow --apply when two photos share a time")
    args = ap.parse_args(argv)

    try:
        names = read_plan(args.plan)
        photos, other = list_photos(args.folder)
        if len(photos) != len(names):  # check before reading any EXIF
            raise PlanError(f"{len(photos)} photos in the folder but {len(names)} names in the plan "
                            f"-> nothing renamed")
        times = capture_times(args.folder, photos, args.order)
        pairs, ties = make_plan(args.folder, names, times)
    except PlanError as e:
        print(f"REFUSED: {e}")
        return 2

    if other:
        print(f"not photos, left alone: {other}")
    print(f"order: {args.order}; {len(pairs)} photos")
    for i, (old, new) in enumerate(pairs, 1):
        when = dt.datetime.fromtimestamp(times[old]).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
        print(f"{i:3d}  {when}  {old}  ->  {new}")
    for fs in ties:
        print(f"WARNING: same {args.order} time, ordered by file name: {fs}")

    if not args.apply:
        print("DRY RUN: nothing renamed. Check the list, then add --apply.")
        return 0
    if ties and not args.allow_ties:
        print("REFUSED: ties in capture time; check the order above and add --allow-ties if it is right")
        return 2
    try:
        n = apply_plan(args.folder, pairs)
    except PlanError as e:
        print(f"REFUSED: {e}")
        return 2
    print(f"renamed {n} file(s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
