"""LOOKA - Eyeblink8 features for the counting-rule decision (paste this whole file into ONE Colab cell).

Eyeblink8 (blinkingmatters.com/research, GPL3): 8 home-webcam videos, 4 people, 408 labelled blinks. Role (AI plan,
Manager OK 2026-12-12): development evaluation only - the counting rule is chosen on MPEblink val + Eyeblink8;
never used to train model weights. Time box: if it does not download directly or takes more than half a day, drop it.
Safety: the zip is downloaded to Colab only (never to a laptop), LISTED first; only video files are extracted, one at a
time; the .tag label files are read in memory; anything else is reported and never extracted. Nothing from the zip runs.
Steps
  1. checks the download size before downloading (stops above ZIP_LIMIT_GB), downloads to /content,
  2. lists the zip: video + .tag pairs, unpaired videos, other members (not extracted), blinks per .tag,
  3. per video: extract -> 15 fps -> MediaPipe on the whole frame (largest face) -> the same features and 60x36 crops
     as MPEblink / RLDD -> Drive `looka/processed/eyeblink8/val/<clip>.npz`, then the video is deleted,
  4. checks every output (rows, face found %, source fps, blinks left after 15 fps), deletes the zip from /content.
Resumable: finished videos are skipped.
"""
import json
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

from google.colab import drive

URL = "https://www.blinkingmatters.com/files/upload/research/eyeblink8.zip"
ZIP_LIMIT_GB = 5.0
EXPECTED_BLINKS = 408  # stated on the source page
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"

drive.mount("/content/drive")
LOOKA = Path("/content/drive/MyDrive/looka")
CODE, WORK = Path("/content/code"), Path("/content/work_eb8")
shutil.rmtree(CODE, ignore_errors=True)
with zipfile.ZipFile(LOOKA / "code" / "looka_ml_code.zip") as zf:
    zf.extractall(CODE)
    COMMIT = zf.comment.decode().strip()[:7] or "unknown"
sys.path.insert(0, str(CODE))
if "Eyeblink8Source" not in (CODE / "ml" / "common" / "blink_features.py").read_text():
    raise SystemExit("the code zip on Drive is too old (no Eyeblink8Source): upload the new looka_ml_code.zip, then run again")
print("code commit:", COMMIT)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "mediapipe"], check=True)

import numpy as np  # noqa: E402

for _m in [m for m in sys.modules if m == "ml" or m.startswith("ml.")]:  # a re-run must import the NEW code
    del sys.modules[_m]
from ml.common import blink_features as bf  # noqa: E402
from ml.common import metrics as mt  # noqa: E402

OUT = LOOKA / "processed"
DEST = OUT / "eyeblink8" / "val"
WORK.mkdir(exist_ok=True)
MODEL = WORK / "face_landmarker.task"
if not MODEL.exists():
    subprocess.run(["wget", "-q", "-O", str(MODEL), MODEL_URL], check=True)

# 1. size check, then download (Colab disk only)
LOCAL = WORK / "eyeblink8.zip"
if not LOCAL.exists():
    req = urllib.request.Request(URL, method="HEAD")
    with urllib.request.urlopen(req, timeout=60) as r:
        size = int(r.headers.get("Content-Length") or 0)
    print(f"download size: {size / 1e9:.2f} GB (0 = not reported by the server)")
    if size > ZIP_LIMIT_GB * 1e9:
        raise SystemExit(f"over {ZIP_LIMIT_GB} GB: STOP - paste this output back")
    free_gb = shutil.disk_usage("/content").free / 1e9
    if size and free_gb < size / 1e9 + 3:
        raise SystemExit("not enough free Colab disk: STOP")
    part = LOCAL.with_suffix(".part")
    with urllib.request.urlopen(URL, timeout=120) as r, open(part, "wb") as f:
        got = 0
        while chunk := r.read(1 << 22):
            got += len(chunk)
            if got > ZIP_LIMIT_GB * 1e9:
                f.close()
                part.unlink()
                raise SystemExit(f"download passed {ZIP_LIMIT_GB} GB: STOP - paste this output back")
            f.write(chunk)
    part.rename(LOCAL)
print(f"zip on Colab: {LOCAL.stat().st_size / 1e9:.2f} GB")

# 2. listing (nothing extracted yet)
src = bf.Eyeblink8Source(LOCAL)
sizes = {i.filename: i.file_size for i in src.zf.infolist()}
print(f"\nzip listing: {len(src.videos)} videos, {len(src.tags)} .tag files, {len(src.unpaired)} videos without a .tag, "
      f"{len(src.skipped)} other members (NOT extracted)")
total_blinks = 0
for v, t in sorted(src.pairs.items()):
    flags, base, nb = src.labels(v)
    total_blinks += nb
    print(f"  video {v} ({sizes[v] / 1e6:.0f} MB) + {Path(t).name}: frame IDs start at {base}, {len(flags)} frames, {nb} blinks")
for v in src.unpaired:
    print(f"  NO TAG (skipped) {v}")
for n in src.skipped:
    print(f"  SKIP  {n} ({sizes.get(n, 0) / 1e6:.2f} MB)")
print(f"blinks in .tag files: {total_blinks} (source page: {EXPECTED_BLINKS})")
if not src.pairs or total_blinks == 0:
    raise SystemExit("no labelled videos found: STOP - paste this output back")
if abs(total_blinks - EXPECTED_BLINKS) > 0.1 * EXPECTED_BLINKS:
    print("WARNING: blink count differs from the source page by more than 10 % - paste this output back before using it")

# 3. extraction (videos one at a time, deleted after use)
bf.run(src, "val", OUT, str(MODEL), WORK / "tmp", keep60=True, jpeg_quality=85)

# 4. checks
report, events15 = [], 0
for c in src.clips("val"):
    p = DEST / f"{c.clip_id}.npz"
    if not p.exists():
        report.append({"clip": c.clip_id, "missing": True})
        continue
    with np.load(p) as z:
        ok = z["status"] == bf.OK
        n_ev = len(mt.events_from_frames(z["blink"].astype(int)))
        events15 += n_ev
        report.append({"clip": c.clip_id, "MB": round(p.stat().st_size / 1e6, 1), "rows_15fps": int(len(ok)),
                       "face_ok_%": round(100 * ok.mean(), 1), "src_fps": float(z["fps"][0]), "blinks_15fps": n_ev,
                       "left60": "left60" in z.files})
for r in report:
    print(r)
print(f"blinks left after 15 fps: {events15} of {total_blinks} (very short blinks can fall between two kept frames)")
src.zf.close()
if all(not r.get("missing") for r in report):
    LOCAL.unlink()
    shutil.rmtree(WORK / "tmp", ignore_errors=True)
(DEST.parent / "done_eyeblink8.json").write_text(json.dumps({"commit": COMMIT, "report": report, "tag_blinks": total_blinks,
                                                              "skipped_members": src.skipped, "unpaired": src.unpaired}))
print("ALL DONE - paste the output from 'zip listing' down")
