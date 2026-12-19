"""LOOKA - does the 5-frame blink CNN still win at the phone's ~15 fps? (paste this whole file into ONE Colab cell)

Runs ml/blink/eval_fps_mpeblink.py on MPEblink VAL (test is never read), no training.
Before running
  * Runtime -> Change runtime type -> T4 GPU is faster; CPU also works.
  * Drive `My Drive/looka/code/looka_ml_code.zip` must hold the code of this commit or later
    (made with `git archive -o looka_ml_code.zip HEAD ml/__init__.py ml/common ml/blink`).
    git archive writes the commit hash into the zip comment; this cell reads it from there.
  * `My Drive/looka/models/mpb-cnn-k5-001.pt` and `My Drive/looka/mpeblink_processed/mediapipe_scores.npz`
    are already on Drive from the earlier runs.
Writes `looka/runs/<RUN_ID>.json` and `looka/models/scores_<RUN_ID>.npz` (no images).
The train + val clip files are first copied from Drive to the Colab disk (/content/frames): reading
hundreds of files straight from Drive can drop the Drive connection ("Transport endpoint is not
connected"). The copy skips files already copied and remounts Drive and retries if it drops.
"""
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

from google.colab import drive

RUN_ID = "fps15-001"
CHECKPOINT = "mpb-cnn-k5-001.pt"
TARGET_FPS = "15"

drive.mount("/content/drive")
LOOKA = Path("/content/drive/MyDrive/looka")
CODE = Path("/content/code")
with zipfile.ZipFile(LOOKA / "code" / "looka_ml_code.zip") as zf:
    zf.extractall(CODE)
    COMMIT = zf.comment.decode().strip()[:7] or "unknown"
sys.path.insert(0, str(CODE))
if not (CODE / "ml" / "blink" / "eval_fps_mpeblink.py").exists():
    raise SystemExit("the code zip on Drive is too old: make it again on the laptop after git pull, then upload it")
print("code commit:", COMMIT)
print(subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout if shutil.which("nvidia-smi") else "no GPU: running on CPU (slower)")

from ml.blink import eval_fps_mpeblink  # noqa: E402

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

eval_fps_mpeblink.main([
    "--frames", str(LOCAL),
    "--fps-file", str(LOOKA / "mpeblink_processed" / "mediapipe_scores.npz"),
    "--checkpoint", str(LOOKA / "models" / CHECKPOINT),
    "--target-fps", TARGET_FPS, "--run-id", RUN_ID, "--commit", COMMIT,
    "--runs-dir", str(LOOKA / "runs"), "--out-dir", str(LOOKA / "models"),
])
