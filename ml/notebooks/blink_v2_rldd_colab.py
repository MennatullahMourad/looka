"""LOOKA - Blink v2: UTA-RLDD features, ONE zip per run (paste this whole file into ONE Colab cell).

RLDD has no blink labels: it is unlabelled data for teacher soft labels later (blink = 255; the video's
self-reported state 0 / 5 / 10 from the file name is kept as `state`). Nothing from RLDD ever goes to the laptop.
Safety: the zip is only LISTED and then video files (.mp4 .mov .avi .mkv .m4v) are extracted one at a time; anything
else (scripts, executables, documents) is never extracted and is reported. Nothing from the zip is ever run.
Steps
  1. checks free Colab disk, copies ZIP_NAME from Drive `looka/data/Drowsiness/` to /content,
  2. lists the zip, prints videos and skipped members,
  3. per video: extract -> 15 fps -> MediaPipe on the whole frame (largest face) -> features + blendshapes (float16)
     + eyeLookDown + iris vertical position (since 2026-12-05) + 60x36 gray crops (since 2026-12-06, same crop as the phone) + 64x64 RGB eye crops as JPEG q85 -> Drive `looka/processed/rldd_v2/all/<subject>_<state>.npz`
     (rldd_v2 since 2026-12-05; the old-format files in looka/processed/rldd/all/ are not read or changed),
     then the video is deleted,
  4. after the first 2 videos: MB per video and the estimate for all planned videos (N_VIDEOS_ALL); STOPS if over BUDGET_GB,
  5. at the end deletes the zip from /content.
Resumable: finished videos are skipped. Change ZIP_NAME only after the previous zip is done and checked.
"""
import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

from google.colab import drive

ZIP_NAME = "Fold1_part1.zip"
assert ZIP_NAME.startswith("Fold1_"), "only Fold1 is planned (Drive space): STOP - check the plan first"
BUDGET_GB = 4.0  # all RLDD outputs together
N_VIDEOS_ALL = 36  # Fold1 only (Menna 2026-12-06): with 60x36 crops a video is ~45 MB, 180 would be ~8 GB
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"

drive.mount("/content/drive")
LOOKA = Path("/content/drive/MyDrive/looka")
CODE, WORK = Path("/content/code"), Path("/content/work_rldd")
shutil.rmtree(CODE, ignore_errors=True)
with zipfile.ZipFile(LOOKA / "code" / "looka_ml_code.zip") as zf:
    zf.extractall(CODE)
    COMMIT = zf.comment.decode().strip()[:7] or "unknown"
sys.path.insert(0, str(CODE))
if "iris_vertical" not in (CODE / "ml" / "common" / "blink_features.py").read_text():  # 2026-12-05: eyeLookDown + iris position
    raise SystemExit("the code zip on Drive is too old: upload the new looka_ml_code.zip, then run again")
print("code commit:", COMMIT)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "mediapipe"], check=True)

import numpy as np  # noqa: E402

for _m in [m for m in sys.modules if m == "ml" or m.startswith("ml.")]:  # a re-run in the same Colab session
    del sys.modules[_m]  # must import the NEW code, not the copy still in memory (bug seen 2026-12-05)
from ml.common import blink_features as bf  # noqa: E402

SRC = LOOKA / "data" / "Drowsiness" / ZIP_NAME
OUT = LOOKA / "processed"
DEST = OUT / "rldd_v2" / "all"
WORK.mkdir(exist_ok=True)
MODEL = WORK / "face_landmarker.task"
if not MODEL.exists():
    subprocess.run(["wget", "-q", "-O", str(MODEL), MODEL_URL], check=True)


def outputs() -> list[Path]:
    return [p for p in DEST.glob("*.npz") if not p.name.endswith(".part.npz")] if DEST.exists() else []


# 0. every file in rldd_v2 must have the new columns (never mix the two formats)
old = []
for p in outputs():
    with np.load(p) as z:
        if "look_down_left" not in z.files or "left60" not in z.files:  # 2026-12-06: 60x36 kept (phone parity)
            old.append(p.name)
if old:
    raise SystemExit(f"{len(old)} files in {DEST} miss look_down_* / iris_v_* or the 60x36 crops (left60), e.g. {old[:3]}: STOP - "
                     "check this output (do not delete anything)")

# 1. disk check + copy
zip_gb = SRC.stat().st_size / 1e9
free_gb = shutil.disk_usage("/content").free / 1e9
print(f"{ZIP_NAME}: {zip_gb:.1f} GB | free Colab disk {free_gb:.1f} GB | RLDD outputs on Drive so far "
      f"{sum(p.stat().st_size for p in outputs()) / 1e9:.2f} GB")
LOCAL = WORK / ZIP_NAME
if not (LOCAL.exists() and LOCAL.stat().st_size == SRC.stat().st_size):
    if free_gb < zip_gb + 5:
        raise SystemExit("not enough free Colab disk for the zip + one video: STOP")
    shutil.copyfile(SRC, LOCAL)

# 2. listing (nothing extracted yet)
src = bf.RLDDSource(LOCAL)
sizes = {i.filename: i.file_size for i in src.zf.infolist()}
print(f"\nzip listing: {len(src.videos)} video files, {len(src.skipped)} other members (NOT extracted):")
for n in src.videos:
    print(f"  video  {n}  ({sizes[n] / 1e6:.0f} MB)")
for n in src.skipped:
    print(f"  SKIP   {n}  ({sizes.get(n, 0) / 1e6:.1f} MB)")

# 3 + 4. first 2 videos, size check, then the rest
bf.run(src, "all", OUT, str(MODEL), WORK / "tmp", max_clips=2, keep60=True, jpeg_quality=85)
mine = [p for p in outputs() if p.stem in {c.clip_id for c in src.clips()}]
report = []
for p in sorted(mine):
    with np.load(p) as z:
        n, ok = len(z["status"]), int((z["status"] == bf.OK).sum())
        report.append({"clip": p.stem, "MB": round(p.stat().st_size / 1e6, 2), "rows": n, "face_ok_%": round(100 * ok / max(n, 1), 1),
                       "src_fps": float(z["fps"][0]), "state": int(z["state"][0])})
for r in report:
    print(r)
# check of the 4 reading-filter columns on face-found rows of the videos done so far (manager review 2026-12-05)
NEW_COLS = {"look_down_left": (0.0, 1.0), "look_down_right": (0.0, 1.0), "iris_v_left": (-0.5, 0.5), "iris_v_right": (-0.5, 0.5)}
if not mine:  # a check over zero files proves nothing (bug seen 2026-12-05)
    raise SystemExit(f"no new files in {DEST} to check: STOP - check this output")
bad = []
for p in sorted(mine):
    with np.load(p) as z:
        ok = z["status"] == bf.OK
        for col, (lo, hi) in NEW_COLS.items():
            v = z[col][ok].astype(np.float32)
            n_nan = int(np.isnan(v).sum())
            fin = v[~np.isnan(v)]
            stats = (float(fin.min()), float(np.median(fin)), float(fin.max())) if len(fin) else (float("nan"),) * 3
            print(f"  {p.stem} {col}: min {stats[0]:+.3f} median {stats[1]:+.3f} max {stats[2]:+.3f} | NaN {n_nan} of {ok.sum()}")
            if n_nan or not len(fin) or stats[0] < lo or stats[2] > hi:
                bad.append(f"{p.stem}:{col}")
        if "left60" not in z.files or len(z["left60"]) != len(z["status"]):  # 60x36 crops must be there (phone parity)
            bad.append(f"{p.stem}:left60 missing")
if bad:
    raise SystemExit(f"odd values in the new columns ({bad}): STOP - check this output")
print("new columns: no NaN on face-found rows, all values inside the expected ranges")
all_out = outputs()
mb_per_video = sum(p.stat().st_size for p in all_out) / 1e6 / max(len(all_out), 1)
est_gb = mb_per_video * N_VIDEOS_ALL / 1e3
print(f"\nSIZE: {mb_per_video:.1f} MB per video ({len(all_out)} done) -> estimate {est_gb:.2f} GB for all {N_VIDEOS_ALL} planned videos")
if est_gb > BUDGET_GB:
    raise SystemExit(f"estimate over {BUDGET_GB} GB: STOP - check this output before going on")
bf.run(src, "all", OUT, str(MODEL), WORK / "tmp", keep60=True, jpeg_quality=85)

# 5. clean up
done = [c.clip_id for c in src.clips() if (DEST / f"{c.clip_id}.npz").exists()]
src.zf.close()
if len(done) == len(src.videos):
    LOCAL.unlink()
    shutil.rmtree(WORK / "tmp", ignore_errors=True)
    print(f"\n{ZIP_NAME}: all {len(done)} videos done, zip deleted from /content")
total = sum(p.stat().st_size for p in outputs()) / 1e9
(DEST.parent / f"done_{ZIP_NAME}.json").write_text(json.dumps({"zip": ZIP_NAME, "commit": COMMIT, "videos": done,
                                                                "skipped_members": src.skipped, "rldd_total_GB": round(total, 3)}))
print(f"RLDD outputs on Drive: {total:.2f} GB\nALL DONE - send everything from 'zip listing' down")
