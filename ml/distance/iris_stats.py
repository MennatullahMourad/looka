r"""iris-001 (Task 1, 2026-11-23): distribution of iris measurements on the dist-001 + dist-002 photos.

Measures, per photo, with ml/distance/iris_px.py as it is (limits NOT changed):
  da, db     = diameter (px) of each iris (mean of the two edge-to-edge distances)
  mismatch   = |da - db| / max(da, db)       -> what MAX_EYE_MISMATCH (0.15) is compared with
  iris_px    = (da + db) / 2                 -> what MIN_IRIS_PX (8 px) is compared with
  hv         = per eye, |horizontal - vertical| / max   (landmark-fit noise inside one eye)
  iris_frac  = iris_px / image LONG side      (to translate px to the phone's 640x480 stream, long side 640)
Then groups by person + true distance (spread of photos at the same distance).

Photos are only read, never written. Prints numbers only (no frames, no crops).

Usage (D:\looka-venv; MediaPipe needs the 8.3 short path on Shaimaa's laptop):
    python -m ml.distance.iris_stats --model C:\Users\96AC~1\looka\ml\data\models\face_landmarker.task ^
        --person brother=C:\Users\96AC~1\looka\ml\data\iris_photos\brother ^
        --person sister=C:\Users\96AC~1\looka\ml\data\iris_photos\sister
"""
from __future__ import annotations

import math
import statistics

from ml.distance import iris_px as ip
from ml.distance.photo_ruler_check import list_photos, true_cm_from_name


def _one_eye(landmarks, idx, w, h):
    """(horizontal, vertical) edge-to-edge distances of one iris, px."""
    _, a, b, c, d = idx
    pa, pb, pc, pd = (ip._px(landmarks[i], w, h) for i in (a, b, c, d))
    return math.dist(pa, pc), math.dist(pb, pd)


def measure(path: str, model: str) -> dict:
    landmarks, w, h = ip.detect_landmarks(path, model)
    r = ip.iris_px_from_landmarks(landmarks, w, h)
    out = {"file": path.replace("\\", "/").split("/")[-1], "true_cm": true_cm_from_name(path),
           "width": w, "height": h, "reliable": r["reliable"], "reason": r["reason"],
           "iris_px": r["iris_px"], "landmarks": landmarks}
    if landmarks:
        ha, va = _one_eye(landmarks, ip.IRIS_A, w, h)
        hb, vb = _one_eye(landmarks, ip.IRIS_B, w, h)
        da, db = (ha + va) / 2, (hb + vb) / 2
        out.update(da=da, db=db, mismatch=abs(da - db) / max(da, db),
                   hv_a=abs(ha - va) / max(ha, va), hv_b=abs(hb - vb) / max(hb, vb),
                   iris_frac=out["iris_px"] / max(w, h))
    return out


def detect_landmarks_resized(path: str, model: str, long_side: int):
    """Face Landmarker on the photo shrunk IN MEMORY to long_side px (box filter, ~sensor binning).

    The file is not modified and the small image is not saved. A plain resize of a 12 MP photo is
    only an approximation of the phone's 640x480 stream (different crop / ISP / compression)."""
    import mediapipe as mp
    import numpy as np
    from mediapipe.tasks.python import BaseOptions, vision
    from PIL import Image, ImageOps

    img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")  # same orientation MediaPipe uses
    k = long_side / max(img.size)
    small = img.resize((round(img.width * k), round(img.height * k)), Image.Resampling.BOX)
    options = vision.FaceLandmarkerOptions(base_options=BaseOptions(model_asset_path=model),
                                           running_mode=vision.RunningMode.IMAGE, num_faces=1)
    with vision.FaceLandmarker.create_from_options(options) as lmk:
        res = lmk.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.asarray(small).copy()))
    faces = res.face_landmarks
    return ([(p.x, p.y) for p in faces[0]] if faces else None), small.width, small.height, img.size


def measure_people(people: list[tuple[str, str]], model: str, long_side: int | None = None) -> list[dict]:
    rows = []
    for name, folder in people:
        for p in list_photos(folder):
            m = measure(p, model)
            m["person"] = name
            if long_side:
                lms, w, h, full = detect_landmarks_resized(p, model, long_side)
                m["oriented_size_ok"] = full == (m["width"], m["height"])
                r = ip.iris_px_from_landmarks(lms, w, h)
                m["small"] = {"iris_px": r["iris_px"], "reliable": r["reliable"], "reason": r["reason"],
                              "scale": max(m["width"], m["height"]) / max(w, h)}
                if lms:
                    da = sum(_one_eye(lms, ip.IRIS_A, w, h)) / 2
                    db = sum(_one_eye(lms, ip.IRIS_B, w, h)) / 2
                    m["small"]["mismatch"] = abs(da - db) / max(da, db)
            rows.append(m)
    return rows


def parse_people(values: list[str]) -> list[tuple[str, str]]:
    out = []
    for v in values:
        name, _, folder = v.partition("=")
        if not folder:
            raise SystemExit(f"--person must be name=folder, got {v!r}")
        out.append((name, folder))
    return out


def add_people_args(ap) -> None:
    """--person name=DIR (repeat) + the old --brother / --sister (kept so old commands still work)."""
    ap.add_argument("--person", action="append", default=[], help="name=folder of dNN_xx photos (repeat)")
    ap.add_argument("--brother", help="same as --person brother=DIR (old form, dist-001)")
    ap.add_argument("--sister", help="same as --person sister=DIR (old form, dist-002)")


def people_from_args(args, min_people: int = 2) -> list[tuple[str, str]]:
    """Ordered (name, folder): --brother first, then --sister, then each --person, as given.

    The brother-then-sister order is what the 2026-11-23 runs used, so old commands give the same
    output order (and the same numbers)."""
    people = []
    if args.brother:
        people.append(("brother", args.brother))
    if args.sister:
        people.append(("sister", args.sister))
    people += parse_people(args.person)
    names = [n for n, _ in people]
    dup = sorted({n for n in names if names.count(n) > 1})
    if dup:
        raise SystemExit(f"person names must be unique, repeated: {dup}")
    if len(people) < min_people:
        raise SystemExit(f"need at least {min_people} people (--person name=DIR, or --brother/--sister)")
    return people


def main(argv=None) -> None:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--person", action="append", required=True, help="name=folder (repeat)")
    ap.add_argument("--long-side", type=int, default=640,
                    help="also measure each photo shrunk in memory to this long side (0 = skip)")
    args = ap.parse_args(argv)
    rows = measure_people(parse_people(args.person), args.model, args.long_side or None)

    print(f"limits in iris_px.py (unchanged): MAX_EYE_MISMATCH={ip.MAX_EYE_MISMATCH}  MIN_IRIS_PX={ip.MIN_IRIS_PX}")
    print("\n| person | file | width | true_cm | da | db | mismatch % | hv eye A % | hv eye B % | iris_px | iris/long side % | reliable |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        if r["landmarks"] is None:
            print(f"| {r['person']} | {r['file']} | {r['width']} | {r['true_cm']:.0f} | - | - | - | - | - | - | - | no_face |")
            continue
        print(f"| {r['person']} | {r['file']} | {r['width']} | {r['true_cm']:.0f} | {r['da']:.2f} | {r['db']:.2f} | "
              f"{100*r['mismatch']:.2f} | {100*r['hv_a']:.2f} | {100*r['hv_b']:.2f} | {r['iris_px']:.2f} | "
              f"{100*r['iris_frac']:.3f} | {r['reliable']} |")

    ms = [r["mismatch"] for r in rows if r["landmarks"]]
    print(f"\nmismatch over {len(ms)} photos: min {100*min(ms):.2f} %  median {100*statistics.median(ms):.2f} %  "
          f"max {100*max(ms):.2f} %")
    for person in dict.fromkeys(r["person"] for r in rows):
        pm = [r["mismatch"] for r in rows if r["person"] == person and r["landmarks"]]
        print(f"  {person}: n={len(pm)}  max {100*max(pm):.2f} %  median {100*statistics.median(pm):.2f} %")

    print("\nsame person + same distance (spread between separate photos, NOT consecutive video frames):")
    print("| person | true_cm | n | iris_px values | spread (max-min)/median % |")
    print("|---|---|---|---|---|")
    groups = {}
    for r in rows:
        if r["landmarks"]:
            groups.setdefault((r["person"], r["true_cm"]), []).append(r["iris_px"])
    for (person, cm), v in groups.items():
        sp = f"{100*(max(v)-min(v))/statistics.median(v):.2f}" if len(v) > 1 else "- (n=1)"
        print(f"| {person} | {cm:.0f} | {len(v)} | {', '.join(f'{x:.2f}' for x in v)} | {sp} |")

    print("\niris size as a fraction of the image long side -> expected px in the 640x480 stream (EyeService, long side 640),")
    print("assuming the 640 stream has the same field of view as the photo (NOT checked):")
    for person in dict.fromkeys(r["person"] for r in rows):
        for cm in sorted({r["true_cm"] for r in rows if r["person"] == person}):
            v = [r["iris_frac"] for r in rows if r["person"] == person and r["true_cm"] == cm and r["landmarks"]]
            if v:
                f = statistics.median(v)
                print(f"  {person} {cm:.0f} cm: iris = {100*f:.3f} % of long side -> ~{640*f:.1f} px at 640;"
                      f" extrapolated to 60 cm (pinhole) ~{640*f*cm/60:.1f} px")

    small = [r for r in rows if r.get("small")]
    if not small:
        return
    print(f"\nshrunk in memory to long side {args.long_side} (approximation of the stream, files untouched):")
    print("| person | file | true_cm | iris_px full | iris_px small | small x scale vs full % | mismatch small % | reliable small |")
    print("|---|---|---|---|---|---|---|---|")
    for r in small:
        s = r["small"]
        if not r["oriented_size_ok"]:
            print(f"| {r['person']} | {r['file']} | orientation/size differs from MediaPipe's file read -> skipped |")
            continue
        if s["iris_px"] is None or r["iris_px"] is None:
            print(f"| {r['person']} | {r['file']} | {r['true_cm']:.0f} | - | - | - | - | {s['reason']} |")
            continue
        rel = 100 * (s["iris_px"] * s["scale"] - r["iris_px"]) / r["iris_px"]
        s["rel"] = rel
        print(f"| {r['person']} | {r['file']} | {r['true_cm']:.0f} | {r['iris_px']:.2f} | {s['iris_px']:.2f} | "
              f"{rel:+.2f} | {100*s.get('mismatch', float('nan')):.2f} | {s['reliable']} |")
    rels = [r["small"]["rel"] for r in small if "rel" in r["small"]]
    if rels:
        print(f"small vs full: mean {statistics.mean(rels):+.2f} %, mean |diff| "
              f"{statistics.mean(abs(x) for x in rels):.2f} %, max |diff| {max(abs(x) for x in rels):.2f} % (n={len(rels)})")
    sm = [r["small"]["mismatch"] for r in small if "mismatch" in r["small"]]
    if sm:
        print(f"mismatch at {args.long_side}: median {100*statistics.median(sm):.2f} %, max {100*max(sm):.2f} %")
    print("same person + same distance at the small size:")
    g = {}
    for r in small:
        if r["small"]["iris_px"] is not None:
            g.setdefault((r["person"], r["true_cm"]), []).append(r["small"]["iris_px"])
    for (person, cm), v in g.items():
        sp = f"{100*(max(v)-min(v))/statistics.median(v):.2f} %" if len(v) > 1 else "- (n=1)"
        print(f"  {person} {cm:.0f} cm: {', '.join(f'{x:.2f}' for x in v)}  spread {sp}")


if __name__ == "__main__":
    main()
