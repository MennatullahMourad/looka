r"""EXIF report: one line of numbers per photo; flags photos without EXIF.

Prints, for every .jpg / .jpeg / .png in FOLDER (sub-folders too with --recursive):
  width x height as shown (after the EXIF Orientation tag) and the stored orientation,
  ISO, exposure time (s), focal length (mm), 35 mm-equivalent focal length (mm),
  capture time (DateTimeOriginal), camera model,
  and NO_EXIF when the file carries no EXIF at all (e.g. sent via WhatsApp) or
  NO_CAMERA_EXIF when it has EXIF but none of ISO / exposure / focal length.
Reads metadata only: never writes, converts or saves an image, and prints no pixels.

Usage:
    python -m ml.data_tools.exif_report FOLDER [--recursive]
"""
from __future__ import annotations

import os

PHOTO_EXTS = (".jpg", ".jpeg", ".png")
ORIENTATION, MODEL = 0x0112, 0x0110
EXIF_IFD = 0x8769
ISO, EXPOSURE, FOCAL, FOCAL35, TIME_ORIG = 0x8827, 0x829A, 0x920A, 0xA405, 0x9003


def photos_in(folder: str, recursive: bool = False) -> list[str]:
    out = []
    if recursive:
        for root, _, files in os.walk(folder):
            out += [os.path.join(root, f) for f in files if f.lower().endswith(PHOTO_EXTS)]
    else:
        out = [os.path.join(folder, f) for f in os.listdir(folder)
               if f.lower().endswith(PHOTO_EXTS) and os.path.isfile(os.path.join(folder, f))]
    return sorted(out)


def _num(v):
    """EXIF rational / int / tuple -> float, or None."""
    if v is None:
        return None
    if isinstance(v, (tuple, list)):
        v = v[0] if v else None
        if v is None:
            return None
    try:
        return float(v)
    except (TypeError, ValueError, ZeroDivisionError):
        return None


def read_exif(path: str) -> dict:
    """Numbers only. Width/height are as displayed (orientation 5-8 swap them)."""
    from PIL import Image
    with Image.open(path) as im:
        w, h = im.size
        ex = im.getexif()
    sub = ex.get_ifd(EXIF_IFD) if ex else {}
    orient = ex.get(ORIENTATION) if ex else None
    if orient in (5, 6, 7, 8):
        w, h = h, w
    out = {"width": w, "height": h, "orientation": orient, "iso": _num(sub.get(ISO)),
           "exposure_s": _num(sub.get(EXPOSURE)), "focal_mm": _num(sub.get(FOCAL)),
           "focal35_mm": _num(sub.get(FOCAL35)), "time": sub.get(TIME_ORIG),
           "model": ex.get(MODEL) if ex else None}
    if not ex or len(ex) == 0:
        out["flag"] = "NO_EXIF"
    elif all(out[k] is None for k in ("iso", "exposure_s", "focal_mm")):
        out["flag"] = "NO_CAMERA_EXIF"
    else:
        out["flag"] = ""
    return out


def _fmt(v, spec=""):
    if v is None:
        return "-"
    return format(v, spec) if spec else str(v).strip()


def _exposure(s):
    if s is None:
        return "-"
    return f"1/{1 / s:.0f} ({s:.4f})" if 0 < s < 1 else f"{s:.3f}"


def main(argv=None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="EXIF numbers per photo (metadata only)")
    ap.add_argument("folder")
    ap.add_argument("--recursive", action="store_true")
    args = ap.parse_args(argv)

    files = photos_in(args.folder, args.recursive)
    if not files:
        print("no .jpg / .jpeg / .png files found")
        return 1
    print("| file | width | height | orientation | ISO | exposure s | focal mm | focal 35mm | time | model | flag |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    flagged = 0
    for p in files:
        name = os.path.relpath(p, args.folder)
        try:
            r = read_exif(p)
        except Exception as e:  # unreadable file: report, keep going
            print(f"| {name} | - | - | - | - | - | - | - | - | - | UNREADABLE ({type(e).__name__}) |")
            flagged += 1
            continue
        flagged += bool(r["flag"])
        print(f"| {name} | {r['width']} | {r['height']} | {_fmt(r['orientation'])} | {_fmt(r['iso'], '.0f')} | "
              f"{_exposure(r['exposure_s'])} | {_fmt(r['focal_mm'], '.2f')} | {_fmt(r['focal35_mm'], '.0f')} | "
              f"{_fmt(r['time'])} | {_fmt(r['model'])} | {r['flag']} |")
    print(f"\n{len(files)} photo(s), {flagged} flagged")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
