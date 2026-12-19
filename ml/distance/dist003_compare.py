r"""dist-003 step 4: compare distance methods that need no per-child calibration (numbers only).

Refuses to run if ml/distance/dist003_config.json is not committed exactly as in git HEAD,
if a required config field is null, if the EXIF check fails (rule 3), or if the YOLO CSV does not
match the photos (same ids + sha256). Then, per photo: MediaPipe Face Landmarker (iris_px.py gate,
unchanged) -> iris / iris-centre / face-width px, YOLO box width from the CSV, all normalised to
ref_width_px; face_measures.estimate_all; prints the tables of the plan and writes the per-photo
numbers to ml/data/dist003/dist003_rows.csv (gitignored). No image is shown or saved.

Usage (D:\looka-venv; MediaPipe cannot open non-ASCII paths -> --root = 8.3 short path of the repo):
    python -m ml.distance.dist003_compare --config ml/distance/dist003_config.json ^
        --model C:\Users\96AC~1\looka\ml\data\models\face_landmarker.task --root C:\Users\96AC~1\looka
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import subprocess
import sys

from ml.distance import face_measures as fm
from ml.distance import iris_px as ip

DEFAULT_YOLO_CSV = "ml/data/dist003/yolo_boxes.csv"
DEFAULT_OUT = "ml/data/dist003/dist003_rows.csv"


def config_committed(path: str) -> str | None:
    """None if path is tracked and identical to HEAD, else the problem."""
    if subprocess.run(["git", "ls-files", "--error-unmatch", path], capture_output=True).returncode:
        return f"{path} is not committed"
    if subprocess.run(["git", "diff", "--quiet", "HEAD", "--", path]).returncode:
        return f"{path} differs from git HEAD (any change = new run id + new commit)"
    return None


def build_record(pid: str, person: str, true_cm: float, landmarks, w: int, h: int,
                 exif: dict, yolo: dict | None, cfg: dict) -> dict:
    """Pure: one photo's measurements, normalised to ref_width_px. MediaPipe gate = iris_px.py."""
    ref_w = cfg["ref_width_px"]["value"]
    gate = ip.iris_px_from_landmarks(landmarks, w, h)
    ok = gate["reliable"]
    ipd = fm.landmark_dist_px(landmarks, tuple(cfg["landmarks"]["iris_centres"]), w, h)
    face = fm.landmark_dist_px(landmarks, tuple(cfg["landmarks"]["face_width"]), w, h)
    iris_h = fm.iris_horizontal_px(landmarks, w, h, cfg["landmarks"]["iris_horizontal_pairs"])
    box = None
    if yolo and int(yolo["n_boxes"]) > 0:
        box = fm.normalise_px(float(yolo["box_w_px"]), int(yolo["img_w"]), ref_w)
    focal = None
    if exif.get("f35"):
        focal = fm.focal_px_from_exif(exif["f35"], exif["width"], exif["height"], ref_w)
    return {
        "id": pid, "person": person, "true_cm": true_cm, "img_w": w,
        "reason": None if ok else gate["reason"],
        "focal": focal,
        "iris": fm.normalise_px(gate["iris_px"], w, ref_w) if ok else None,
        "iris_h": fm.normalise_px(iris_h, w, ref_w) if ok else None,
        "ipd": fm.normalise_px(ipd, w, ref_w) if ok else None,
        "face": fm.normalise_px(face, w, ref_w) if ok else None,
        "box": box,
    }


def _f(v, nd=2) -> str:
    return "-" if v is None else f"{v:.{nd}f}"


def print_metrics_table(title: str, rows: list[dict], methods, persons, cfg: dict, by_distance=False) -> None:
    ev = cfg["evaluation"]
    print(f"\n== {title} ==")
    print("method\tperson\tdist\tn\tfail\tMAE\tbias\tmax|e|\twithin%\tfalse_too_close\tfalse_ok")
    for m in methods:
        for p in persons:
            pr = [r for r in rows if r["person"] == p]
            groups = sorted({r["true_cm"] for r in pr}) if by_distance else [None]
            for d in groups:
                g = [r for r in pr if d is None or r["true_cm"] == d]
                if not g:
                    continue
                s = fm.metrics(g, m, ev["too_close_cm"], ev["tolerance_cm"])
                print(f"{m}\t{p}\t{'all' if d is None else int(d)}\t{s['n']}\t{s['failures']}\t"
                      f"{_f(s['mae_cm'])}\t{_f(s['bias_cm'])}\t{_f(s['max_abs_cm'])}\t{_f(s['within_pct'], 0)}\t"
                      f"{s['false_too_close']}\t{s['false_ok']}")


def main(argv=None) -> int:
    import argparse

    from ml.distance.exif_check import read_exif
    from ml.distance.photo_ruler_check import list_photos, true_cm_from_name

    ap = argparse.ArgumentParser(description="dist-003 comparison (numbers only)")
    ap.add_argument("--config", required=True)
    ap.add_argument("--model", required=True, help="face_landmarker.task (8.3 short path)")
    ap.add_argument("--root", default=".", help="repo root as an 8.3 short path for MediaPipe")
    ap.add_argument("--yolo-csv", default=DEFAULT_YOLO_CSV)
    ap.add_argument("--out", default=DEFAULT_OUT)
    args = ap.parse_args(argv)

    problem = config_committed(args.config)
    if problem:
        print("STOP:", problem)
        return 1
    with open(args.config, "rb") as f:
        raw = f.read()
    cfg = json.loads(raw.decode("utf-8"))
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    print(f"run {cfg['run_id']}  commit {commit}  config sha256 {hashlib.sha256(raw).hexdigest()[:16]}")
    print("IPD mm used:", {p: cfg["ipd_mm"][v["ipd_key"]]["value"] for p, v in cfg["persons"].items()})
    problems = fm.config_problems(cfg)
    if problems:
        print("STOP:", "; ".join(problems))
        return 1

    with open(args.yolo_csv, encoding="utf-8") as f:
        yolo = {r["photo_id"]: r for r in csv.DictReader(f)}

    exif_recs, records, horiz = [], [], []
    for person, p in cfg["persons"].items():
        for path in list_photos(os.path.join(args.root, p["dir"])):
            pid = fm.photo_id(person, path)
            ex = {"id": pid, **read_exif(path)}
            exif_recs.append(ex)
            y = yolo.get(pid)
            if y is None or y["sha256"] != ex["sha256"]:
                print(f"STOP: YOLO CSV has no row for {pid} or its sha256 differs (re-run step 3)")
                return 1
            landmarks, w, h = ip.detect_landmarks(path, args.model)
            if (w, h) != (ex["width"], ex["height"]) or int(y["img_w"]) != w:
                print(f"STOP: {pid}: image size differs between MediaPipe / EXIF / YOLO")
                return 1
            records.append(build_record(pid, person, true_cm_from_name(path), landmarks, w, h, ex, y, cfg))
            horiz.append((pid, *fm.pairs_horizontal(landmarks, w, h, cfg["landmarks"]["iris_horizontal_pairs"])))
            del landmarks
    problems = fm.exif_problems(exif_recs)
    if problems:
        print("STOP (rule 3):", "; ".join(problems))
        return 1

    # Pre-registered M1Ah sanity check (report only, never used to tune): pairs must be horizontal.
    print("\n== M1Ah check: |dx| > |dy| for 469-471 and 474-476 (px) ==")
    print("id\thorizontal\tdx1\tdy1\tdx2\tdy2")
    for pid, ok, d in horiz:
        nums = "\t".join(f"{v:.1f}" for xy in d for v in xy) if d else "no face"
        print(f"{pid}\t{ok}\t{nums}")
    bad = [pid for pid, ok, d in horiz if d and not ok]
    if bad:
        print(f"STOP: M1Ah pairs not horizontal on {bad} -- tell Shaimaa before using M1Ah (no estimates computed)")
        return 1

    rows = fm.estimate_all(records, cfg)
    fit_cm = float(cfg["family_b"]["fit_distance_cm"])
    persons = list(cfg["persons"])
    k_b = fm.fit_family_b(records, cfg["family_b"]["fit_person"], fit_cm)
    print("Family B constants K (px*cm at ref width):", {m: _f(v, 1) for m, v in k_b.items()})
    print("focal px (normalised) per person:",
          {p: sorted({round(r["focal"], 1) for r in records if r["person"] == p and r["focal"]}) for p in persons})

    print("\n== every photo (e = estimated - ruler, cm; FAIL(reason)) ==")
    print("id\trole\ttrue\tgate\t" + "\t".join(fm.METHODS))
    for r in rows:
        cells = [f"{r['est'][m]:.2f} ({r['est'][m] - r['true_cm']:+.2f})" if r["est"][m] is not None
                 else f"FAIL({r['fail'][m]})" for m in fm.METHODS]
        print(f"{r['id']}\t{r['role'] or '-'}\t{int(r['true_cm'])}\t{r['reason'] or 'ok'}\t" + "\t".join(cells))

    main_rows = fm.main_set(rows, fit_cm)
    common = fm.common_set(main_rows)
    print_metrics_table("main set (non-d40), all photos incl. failures", main_rows, fm.METHODS, persons, cfg)
    print(f"\ncommon set: {len(common)} of {len(main_rows)} main-set photos where every method succeeded")
    print_metrics_table("common set", common, fm.METHODS, persons, cfg)
    print_metrics_table("main set per distance", main_rows, fm.METHODS, persons, cfg, by_distance=True)
    child_all = [r for r in rows if r["person"] != cfg["family_b"]["fit_person"]]
    print_metrics_table("child, all photos (Family A and B only)", child_all, fm.FAMILY_AB,
                        [p for p in persons if p != cfg["family_b"]["fit_person"]], cfg)
    print(f"\nphotos where MediaPipe found no face but YOLO found a box: {fm.mp_failed_yolo_found(rows)} of {len(rows)}")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["id", "person", "role", "true_cm", "gate"] + [f"{m}_cm" for m in fm.METHODS]
                    + [f"{m}_fail" for m in fm.METHODS])
        for r in rows:
            wr.writerow([r["id"], r["person"], r["role"], r["true_cm"], r["reason"] or "ok"]
                        + [_f(r["est"][m], 3) if r["est"][m] is not None else "" for m in fm.METHODS]
                        + [r["fail"][m] or "" for m in fm.METHODS])
    print(f"per-photo numbers written to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
