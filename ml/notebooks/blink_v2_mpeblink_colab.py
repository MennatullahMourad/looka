"""LOOKA - Blink v2 STEP 1 on MPEblink: features + baseline table (paste this whole file into ONE Colab cell).

MPEblink TRAIN + VAL only. The test split is never extracted or read (MPEblinkSource refuses it).
1. Downloads MPEblink.zip (Zenodo, 21.6 GB) to the Colab disk (/content), checks the MD5.
2. ml/common/blink_features for train and val at 15 fps -> Drive `looka/processed/mpeblink/<split>/<clip>.npz`
   (features + 60x36 gray crops + 64x64 RGB crops as JPEG q85). Resumable: finished clips are skipped, so after a
   disconnect just run the cell again. Each video is deleted from /content right after it is processed.
   Size guard: after the first 20 clips it prints MB/clip and the estimate for all clips, and STOPS if the
   estimate is over BUDGET_GB (Drive is shared with the RLDD outputs, max 4 GB).
3. ml/blink/baselines_v2 -> the table (always-open, blendshape, EAR, k5, k9, BlinkLinMulT blinkcnn and
   blinklint-union), thresholds picked on train, scored on val. Writes `looka/runs/baseline-v2-001.json`.
Before running
  * Upload the NEW `looka_ml_code.zip` to `My Drive/looka/code/` (the cell checks it).
  * Our checkpoints in `looka/models/`: K5_CKPT and K9_CKPT below (a missing one is skipped and reported).
No face images leave Colab except the eye crops inside the .npz files on your own Drive.
"""
import hashlib
import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

from google.colab import drive

RUN_ID = "baseline-v2-001"
BUDGET_GB = 2.0  # MPEblink outputs on Drive; RLDD gets 4 GB of the ~6.5 GB free
K5_CKPT = "mpb-cnn-k5-001.pt"
K9_CKPT = "t2-s9-a07-seed1.pt"
EXTERNAL = "blinkcnn,blinklint-union"
ZENODO_URL = "https://zenodo.org/records/7754768/files/MPEblink.zip?download=1"
ZIP_MD5 = "c4a596ba4ebc249c069137aef9eb8811"
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"

drive.mount("/content/drive")
LOOKA = Path("/content/drive/MyDrive/looka")
CODE, WORK = Path("/content/code"), Path("/content/work")
shutil.rmtree(CODE, ignore_errors=True)
with zipfile.ZipFile(LOOKA / "code" / "looka_ml_code.zip") as zf:
    zf.extractall(CODE)
    COMMIT = zf.comment.decode().strip()[:7] or "unknown"
sys.path.insert(0, str(CODE))
if "jpeg_pack" not in (CODE / "ml" / "common" / "blink_features.py").read_text():
    raise SystemExit("the code zip on Drive is too old: upload the new looka_ml_code.zip, then run again")
print("code commit:", COMMIT)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "mediapipe", "blinklinmult[onnx]"], check=True)

for _m in [m for m in sys.modules if m == "ml" or m.startswith("ml.")]:  # a re-run in the same Colab session
    del sys.modules[_m]  # must import the NEW code, not the copy still in memory (bug seen 2026-12-05)
from ml.blink import baselines_v2  # noqa: E402
from ml.common import blink_features as bf  # noqa: E402

WORK.mkdir(exist_ok=True)
MODEL = WORK / "face_landmarker.task"
if not MODEL.exists():
    subprocess.run(["wget", "-q", "-O", str(MODEL), MODEL_URL], check=True)
ZIP = WORK / "MPEblink.zip"
OUT = LOOKA / "processed"
DEST = OUT / "mpeblink"


def md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def finished(split: str) -> list[Path]:
    return [p for p in (DEST / split).glob("*.npz") if not p.name.endswith(".part.npz")] if (DEST / split).exists() else []


def drive_mb() -> float:
    return sum(p.stat().st_size for s in ("train", "val") for p in finished(s)) / 1e6


COUNTS = DEST / "clip_counts.json"  # number of train / val clips, written once the zip has been read
need = json.loads(COUNTS.read_text()) if COUNTS.exists() else None
if need is None or any(len(finished(s)) < need[s] for s in need):
    if not ZIP.exists() or md5(ZIP) != ZIP_MD5:
        print("downloading MPEblink.zip (21.6 GB) to the Colab disk ...")
        subprocess.run(["wget", "-c", "-q", "--show-progress", "-O", str(ZIP), ZENODO_URL], check=True)
        if md5(ZIP) != ZIP_MD5:
            raise SystemExit("MD5 mismatch: delete /content/work/MPEblink.zip and run again")
    src = bf.MPEblinkSource(ZIP)
    need = {s: len(list(src.clips(s))) for s in ("train", "val")}
    DEST.mkdir(parents=True, exist_ok=True)
    COUNTS.write_text(json.dumps(need))
    print("clips:", need, "| free Colab disk GB:", round(shutil.disk_usage("/content").free / 1e9, 1))
    # size guard on the first 20 train clips
    bf.run(src, "train", OUT, str(MODEL), WORK / "tmp", max_clips=20, jpeg_quality=85)
    done = len(finished("train")) + len(finished("val"))  # drive_mb() counts both splits (bug fixed 2026-12-05)
    per_clip = drive_mb() / max(done, 1)
    est_gb = per_clip * sum(need.values()) / 1e3
    print(f"\nSIZE: {per_clip:.1f} MB/clip after {done} clips -> estimate {est_gb:.2f} GB for train+val")
    if est_gb > BUDGET_GB:
        raise SystemExit(f"estimate over {BUDGET_GB} GB: STOP - check this output before going on")
    import time as _t
    for split in ("val", "train"):  # 10 clips per call, then a progress line
        t0, start = _t.time(), len(finished(split))
        while True:
            before = len(finished(split))
            if before >= need[split]:
                break
            bf.run(src, split, OUT, str(MODEL), WORK / "tmp", max_clips=before + 10, jpeg_quality=85)
            now = len(finished(split))
            eta = (_t.time() - t0) / max(now - start, 1) * (need[split] - now) / 60
            print(f"== PROGRESS {split}: {now}/{need[split]} clips | {drive_mb() / 1e3:.2f} GB on Drive | ~{eta:.0f} min left", flush=True)
            if now == before:
                print("no progress in this batch: STOP - check this output", flush=True)
                break
    print(f"extraction done: {drive_mb() / 1e3:.2f} GB on Drive")

print(f"\n== {RUN_ID} ==")
args = ["--processed", str(DEST), "--external", EXTERNAL, "--min-sec", "20"]
for name, ck in (("k5", K5_CKPT), ("k9", K9_CKPT)):
    if (LOOKA / "models" / ck).exists():
        args += ["--ckpt", f"{name}={LOOKA / 'models' / ck}"]
    else:
        print(f"{name}: {ck} not in looka/models - skipped")
res = baselines_v2.main(args)
(LOOKA / "runs").mkdir(exist_ok=True)
(LOOKA / "runs" / f"{RUN_ID}.json").write_text(json.dumps({"run_id": RUN_ID, "commit": COMMIT, "results": res}, indent=1, default=str))
print(f"\nALL DONE - copy everything from '== {RUN_ID}' down and send it")
