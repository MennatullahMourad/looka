r"""focal-001 (Task 3, 2026-11-23): is the 3.52 cm fallback error from the focal length or the iris size?

What a "focal from person P" really is: focal_P = iris_px_P(40 cm) * 40 / 1.17 = f_true * s_P / 1.17,
where s_P is P's real iris size. So with photos alone, "focal from the brother" and "the brother's
iris size" are the SAME number -- they cannot be separated without a focal length that does not
come from anybody's iris. The sister's photos are original files with EXIF (A36: FocalLength 3.3 mm,
FocalLengthIn35mmFilm 31 mm); the brother's came via WhatsApp and have no EXIF.

This script, on the given people's dNN_xx photos (iris_px.py limits untouched, calibration at 40 cm):
  1. focal per person assuming iris = 1.17 cm, normalised to the image long side (px per px);
     also per distance, to show how far from constant it is (non-pinhole drift);
  2. swap test: each person's photos with each person's focal + 1.17 cm (ruler_test.analyse);
  3. EXIF focal (from --exif-from, default: the first person whose files all carry one
     FocalLengthIn35mmFilm value -- the sister in focal-001) -> 1.17 cm on everybody + the iris
     size each person implies. 35 mm-equivalent is converted two ways because the convention is
     not certain:
       diag : f_px = f35 / 43.27 mm * image diagonal px   (35 mm film diagonal; usual definition)
       long : f_px = f35 / 36 mm    * image long side px
     f35 = 31 is rounded to 1 mm in EXIF (about +-1.6 %).
Photos of other people are assumed to be a plain resize of the same camera's full frame (no crop);
that is NOT checked (the brother's came via WhatsApp).

Usage (D:\looka-venv, 8.3 short paths):
    python -m ml.distance.focal_by_person --model <face_landmarker.task> --person brother=<dir> --person sister=<dir>
    python -m ml.distance.focal_by_person --model <face_landmarker.task> --brother <dir> --sister <dir>   (old form)
"""
from __future__ import annotations

import math
import statistics

from ml.distance.distance import estimate_distance_cm
from ml.distance.iris_stats import add_people_args, people_from_args
from ml.distance.photo_ruler_check import list_photos, measure_photo
from ml.distance.ruler_test import analyse

IRIS_CM = 1.17
FILM_DIAG_MM = math.hypot(36.0, 24.0)  # 43.27


def exif_focal(path: str) -> dict:
    from PIL import Image, ImageOps
    im = Image.open(path)
    sub = im.getexif().get_ifd(0x8769)
    w, h = ImageOps.exif_transpose(im).size
    return {"f_mm": sub.get(0x920A), "f35": sub.get(0xA405), "w": w, "h": h}


def long_side(r):
    return max(r["width"], r["height"])


def measure_with_exif(path: str, model: str) -> dict:
    r = measure_photo(path, model)
    r["exif"] = exif_focal(path)
    if r["exif"]["w"] != r["width"]:  # PIL's oriented width must match MediaPipe's
        raise SystemExit(f"orientation check failed for {path}")
    r["height"] = r["exif"]["h"]
    return r


def pick_exif_person(rec: dict[str, list[dict]]) -> str | None:
    """First person (in the order given) whose files all have the same, non-empty f35."""
    for p, rs in rec.items():
        f35s = {r["exif"]["f35"] for r in rs}
        if len(f35s) == 1 and None not in f35s:
            return p
    return None


def analyse_focal(rec: dict[str, list[dict]], calib_cm: float, exif_person: str | None = None) -> dict:
    """Pure part (no mediapipe). rec: person -> records with file, true_cm, iris_px, reliable,
    width, height and exif {"f_mm", "f35"}. Returns every number the report prints."""
    out = {"per_distance": [], "norm": {}, "swap": [], "exif": None}
    for p, rs in rec.items():
        for cm in sorted({r["true_cm"] for r in rs}):
            v = [r for r in rs if r["true_cm"] == cm and r["reliable"]]
            if not v:
                continue
            px = statistics.median(r["iris_px"] for r in v)
            f = px * cm / IRIS_CM
            L = long_side(v[0])
            out["per_distance"].append({"person": p, "true_cm": cm, "n": len(v), "iris_px": px,
                                        "long_side": L, "focal_px": f, "norm": f / L})
            if cm == calib_cm:
                out["norm"][p] = f / L
    missing = [p for p in rec if p not in out["norm"]]
    if missing:
        raise ValueError(f"no reliable photo at {calib_cm} cm for: {missing}")

    def run(person, focal_norm, label, test_only=True):
        pairs = [(r["true_cm"], estimate_distance_cm(focal_norm * long_side(r), IRIS_CM, r["iris_px"]))
                 for r in rec[person] if r["reliable"] and not (test_only and r["true_cm"] == calib_cm)]
        return {"photos": person, "focal": label, **analyse(pairs)}

    for person in rec:          # photos
        for src in rec:         # whose focal
            out["swap"].append(run(person, out["norm"][src], f"{src}'s (1.17 assumed)"))

    exif_person = exif_person or pick_exif_person(rec)
    if exif_person is None:
        return out
    ex = [r["exif"] for r in rec[exif_person]]
    f35s = {e["f35"] for e in ex}
    if len(f35s) != 1 or None in f35s:
        raise ValueError(f"need one f35 value in {exif_person}'s EXIF, got {sorted(map(str, f35s))}")
    f35 = float(next(iter(f35s)))
    r0 = rec[exif_person][0]
    W, H = r0["width"], r0["height"]
    conv = {"diag": f35 / FILM_DIAG_MM * math.hypot(W, H) / max(W, H), "long": f35 / 36.0}
    res = {"person": exif_person, "f35": f35, "f_mm": sorted({float(e["f_mm"]) for e in ex if e["f_mm"]}),
           "W": W, "H": H, "conv": conv, "test": [], "all": [], "implied": []}
    for test_only, key, suffix in ((True, "test", ""), (False, "all", ", all photos")):
        for k, v in conv.items():
            for person in rec:
                res[key].append(run(person, v, f"EXIF {k}{suffix}", test_only))
    for p, rs in rec.items():
        for cm in sorted({r["true_cm"] for r in rs}):
            v = [r for r in rs if r["true_cm"] == cm and r["reliable"]]
            if v:
                res["implied"].append({
                    "person": p, "true_cm": cm,
                    "diag": statistics.median(r["iris_px"] * cm / (conv["diag"] * long_side(r)) for r in v),
                    "long": statistics.median(r["iris_px"] * cm / (conv["long"] * long_side(r)) for r in v)})
    out["exif"] = res
    return out


def _row(a: dict) -> str:
    return (f"| {a['photos']} | {a['focal']} | {a['n']} | {a['mae_cm']:.2f} | {a['bias_cm']:+.2f} | "
            f"{a['within_3cm_pct']:.0f} | {a['false_ok']} | {a['false_too_close']} |")


def main(argv=None) -> None:
    import argparse

    ap = argparse.ArgumentParser(description="focal per person + swap + EXIF focal (photos)")
    ap.add_argument("--model", required=True)
    add_people_args(ap)
    ap.add_argument("--calib-cm", type=float, default=40.0)
    ap.add_argument("--exif-from", help="person whose EXIF gives the focal (default: first with EXIF)")
    args = ap.parse_args(argv)
    people = people_from_args(args)
    if args.exif_from and args.exif_from not in dict(people):
        raise SystemExit(f"--exif-from {args.exif_from!r} is not one of {[p for p, _ in people]}")

    rec = {p: [measure_with_exif(f, args.model) for f in list_photos(d)] for p, d in people}
    res = analyse_focal(rec, args.calib_cm, args.exif_from)

    print("1. focal assuming iris = 1.17 cm, as a fraction of the image long side (f_px / long_px)")
    print("| person | true_cm | n | median iris_px | long side | focal_px | focal / long side |\n|---|---|---|---|---|---|---|")
    for d in res["per_distance"]:
        print(f"| {d['person']} | {d['true_cm']:.0f} | {d['n']} | {d['iris_px']:.2f} | {d['long_side']} | "
              f"{d['focal_px']:.1f} | {d['norm']:.4f} |")
    first = next(iter(res["norm"]))
    for p, v in res["norm"].items():
        if p != first:
            ratio = v / res["norm"][first]
            print(f"at {args.calib_cm:.0f} cm: {p} / {first} = {ratio:.4f}  ({100*(ratio-1):+.1f} %)")

    hdr = "| photos | focal | n | MAE cm | bias cm | % within 3 | false ok | false too close |\n|---|---|---|---|---|---|---|---|"
    print(f"\n2. swap test, 1.17 cm, test photos only ({args.calib_cm:.0f} cm photos excluded, as in dist-001/002)")
    print(hdr)
    for a in res["swap"]:
        print(_row(a))

    ex = res["exif"]
    if ex is None:
        print("\n3. EXIF: no person has one FocalLengthIn35mmFilm value in all files -> skipped")
        return
    others = {p: sorted({str(r["exif"]["f35"]) for r in rec[p]}) for p in rec if p != ex["person"]}
    print(f"\n3. EXIF ({ex['person']} files): FocalLength {ex['f_mm']} mm, "
          f"FocalLengthIn35mmFilm [{ex['f35']:.0f}] mm; " +
          "; ".join(f"{p} files EXIF f35 = {v}" for p, v in others.items()))
    for k, v in ex["conv"].items():
        print(f"  EXIF focal ({k}) = {v:.4f} x long side = {v * max(ex['W'], ex['H']):.1f} px on the "
              f"{ex['person']}'s {ex['W']}x{ex['H']}")
    print(hdr)
    for a in ex["test"]:
        print(_row(a))
    print(f"  (all reliable photos incl. {args.calib_cm:.0f} cm:)")
    for a in ex["all"]:
        print(_row(a))
    print("\n  iris size implied by the EXIF focal: s = iris_px * true_cm / f_px")
    print("| person | true_cm | s (diag) cm | s (long) cm |\n|---|---|---|---|")
    for d in ex["implied"]:
        print(f"| {d['person']} | {d['true_cm']:.0f} | {d['diag']:.3f} | {d['long']:.3f} |")


if __name__ == "__main__":
    main()
