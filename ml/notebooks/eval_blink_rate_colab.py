"""LOOKA - blink RATE error (blinks/min) per person track at 15 fps (paste this whole file into ONE Colab cell).

Runs ml/blink/eval_blink_rate.py on MPEblink VAL (test never read), no GPU needed, a few minutes.
Uses `looka/models/scores_fps15-001.npz` (from the 15 fps run) and the val clip files for the true blinks.
The code zip on Drive must be from the "--tune" commit or later (the cell checks).
"""
import shutil
import sys
import time
import zipfile
from pathlib import Path

from google.colab import drive

RUN_ID = "rate15-002"
TUNE = True  # rate15-002: counting rule chosen per method on the other half of the val clips

drive.mount("/content/drive")
LOOKA = Path("/content/drive/MyDrive/looka")
CODE = Path("/content/code")
with zipfile.ZipFile(LOOKA / "code" / "looka_ml_code.zip") as zf:
    zf.extractall(CODE)
    COMMIT = zf.comment.decode().strip()[:7] or "unknown"
sys.path.insert(0, str(CODE))
if "def tune_cv" not in (CODE / "ml" / "blink" / "eval_blink_rate.py").read_text():
    raise SystemExit("the code zip on Drive is too old: upload the new looka_ml_code.zip, then run again")
print("code commit:", COMMIT)

# val clip files to the Colab disk first (reading many files from Drive can drop the mount)
SRC, LOCAL = LOOKA / "mpeblink_processed" / "frames" / "val", Path("/content/frames/val")
for attempt in range(5):
    try:
        LOCAL.mkdir(parents=True, exist_ok=True)
        for f in sorted(SRC.glob("*.npz")):
            dst = LOCAL / f.name
            if not (dst.exists() and dst.stat().st_size == f.stat().st_size):
                shutil.copyfile(f, dst)
        break
    except OSError as e:
        print(f"Drive dropped ({e}); remount and retry")
        time.sleep(5)
        drive.mount("/content/drive", force_remount=True)
print("val clip files:", len(list(LOCAL.glob("*.npz"))))

from ml.blink import eval_blink_rate  # noqa: E402

eval_blink_rate.main([
    "--scores", str(LOOKA / "models" / "scores_fps15-001.npz"),
    "--frames", str(LOCAL.parent),
    "--fps-file", str(LOOKA / "mpeblink_processed" / "mediapipe_scores.npz"),
    "--run-id", RUN_ID, "--commit", COMMIT, "--runs-dir", str(LOOKA / "runs"),
    *(["--tune"] if TUNE else []),
])
