"""LOOKA - thinning curve: blink detection and blink-RATE error at 4 / 6 / 8 / 10 / 12 / 15 / 20 fps and the
native rate (paste this whole file into ONE Colab cell).

Runs ml/blink/thinning_curve.py on MPEblink VAL (test never read), no training. T4 GPU is faster
(CPU works). The train + val clip files are copied to the Colab disk first (the fair baseline is fitted
on train, as in fps15-001). Writes `looka/runs/<RUN_ID>.json` (numbers only).
The code zip on Drive must be from the thinning-curve commit or later (the cell checks).
"""
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

from google.colab import drive

RUN_ID = "thin-001"
CHECKPOINT = "mpb-cnn-k5-001.pt"

drive.mount("/content/drive")
LOOKA = Path("/content/drive/MyDrive/looka")
CODE = Path("/content/code")
with zipfile.ZipFile(LOOKA / "code" / "looka_ml_code.zip") as zf:
    zf.extractall(CODE)
    COMMIT = zf.comment.decode().strip()[:7] or "unknown"
sys.path.insert(0, str(CODE))
if not (CODE / "ml" / "blink" / "thinning_curve.py").exists() or "tune_cv" not in (CODE / "ml" / "blink" / "thinning_curve.py").read_text():
    raise SystemExit("the code zip on Drive is too old: make it again on the laptop after git pull, then upload it")
print("code commit:", COMMIT)
print(subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout if shutil.which("nvidia-smi") else "no GPU: running on CPU (slower)")

from ml.blink import thinning_curve  # noqa: E402

SRC = LOOKA / "mpeblink_processed" / "frames"
LOCAL = Path("/content/frames")


def copy_split(split: str, tries: int = 5) -> None:
    for attempt in range(1, tries + 1):
        try:
            files = sorted((SRC / split).glob("*.npz"))
            (LOCAL / split).mkdir(parents=True, exist_ok=True)
            for i, f in enumerate(files, 1):
                dst = LOCAL / split / f.name
                if not (dst.exists() and dst.stat().st_size == f.stat().st_size):
                    shutil.copyfile(f, dst)
                if i % 100 == 0:
                    print(f"  {split}: {i}/{len(files)} copied")
            print(f"{split}: {len(files)} clip files on the Colab disk")
            return
        except OSError as e:
            print(f"  Drive dropped ({e}); remount and retry {attempt}/{tries}")
            time.sleep(5)
            drive.mount("/content/drive", force_remount=True)
    raise SystemExit("Drive keeps dropping: Runtime -> Restart session, then run this cell again")


for split in ("train", "val"):
    copy_split(split)

thinning_curve.main([
    "--frames", str(LOCAL),
    "--fps-file", str(LOOKA / "mpeblink_processed" / "mediapipe_scores.npz"),
    "--checkpoint", str(LOOKA / "models" / CHECKPOINT),
    "--run-id", RUN_ID, "--commit", COMMIT, "--runs-dir", str(LOOKA / "runs"),
])
