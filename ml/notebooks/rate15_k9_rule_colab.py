"""LOOKA - rate15-k9-rule: the k9 model's OWN blink-counting rule (paste this whole file into ONE Colab cell)

MPEblink VAL only (test is never read), no training, CPU is enough.
The phone counts k9 blinks with the k5 rule (0.45 / 0.36 / min 2, rate15-002). Here a small grid is tuned for k9 at
15 fps with the same 2-fold-over-clips scheme as rate15-002 (rule chosen on one half of the val clips, scored on the
other half, both ways), picked by blink-rate MAE (blinks/min):
  close {0.30, 0.35, 0.40, 0.45, 0.50, 0.55}, open = close - {0.05, 0.10}, min run {1, 2, 3}, max run 15 frames.
It prints, per fold, the chosen rule and its held-out MAE next to the current phone rule's, whether the folds agree,
and the rule chosen on ALL val tracks (the one to freeze).
Before running
  * Upload the NEW `looka_ml_code.zip` to `My Drive/looka/code/` (replace the old one); the cell checks it.
  * Already on Drive: `looka/models/scores_fps15-k9-001.npz` (from fps15-k9-001),
    `looka/mpeblink_processed/mediapipe_scores.npz`, `looka/mpeblink_processed/frames/val`.
Writes one JSON run file to `looka/runs/` (numbers only).
"""
import shutil
import sys
import time
import zipfile
from pathlib import Path

from google.colab import drive

RUN_ID = "rate15-k9-rule"
PHONE_RULE = "0.45,0.36,2"  # CnnBlinkDetector today (k5-tuned, BlinkCountRule.K5_TUNED)

drive.mount("/content/drive")
LOOKA = Path("/content/drive/MyDrive/looka")
CODE = Path("/content/code")
shutil.rmtree(CODE, ignore_errors=True)
with zipfile.ZipFile(LOOKA / "code" / "looka_ml_code.zip") as zf:
    zf.extractall(CODE)
    COMMIT = zf.comment.decode().strip()[:7] or "unknown"
sys.path.insert(0, str(CODE))
if "k9_rule_grid" not in (CODE / "ml" / "blink" / "eval_blink_rate.py").read_text():
    raise SystemExit("the code zip on Drive is too old: upload the new looka_ml_code.zip, then run again")
print("code commit:", COMMIT)

from ml.blink import eval_blink_rate  # noqa: E402

SRC = LOOKA / "mpeblink_processed" / "frames"
LOCAL = Path("/content/frames")
RUNS = LOOKA / "runs"
MODELS = LOOKA / "models"
FPS_FILE = LOOKA / "mpeblink_processed" / "mediapipe_scores.npz"

for tries in range(1, 6):
    try:
        files = sorted((SRC / "val").glob("*.npz"))
        (LOCAL / "val").mkdir(parents=True, exist_ok=True)
        for f in files:
            dst = LOCAL / "val" / f.name
            if not (dst.exists() and dst.stat().st_size == f.stat().st_size):
                shutil.copyfile(f, dst)
        print(f"val: {len(files)} clip files on the Colab disk")
        break
    except OSError as e:
        print(f"  Drive dropped ({e}); remount and retry {tries}/5")
        time.sleep(5)
        drive.mount("/content/drive", force_remount=True)
else:
    raise SystemExit("Drive keeps dropping: Runtime -> Restart session, then run this cell again")

if (RUNS / f"{RUN_ID}.json").exists():
    raise SystemExit(f"looka/runs/{RUN_ID}.json already exists: send that file instead of running again")
print(f"\n== {RUN_ID} ==")
eval_blink_rate.main([
    "--scores", str(MODELS / "scores_fps15-k9-001.npz"), "--frames", str(LOCAL), "--fps-file", str(FPS_FILE),
    "--run-id", RUN_ID, "--commit", COMMIT, "--runs-dir", str(RUNS),
    "--tune", "--grid", "k9", "--tune-methods", "cnn", "--phone-rule", PHONE_RULE,
])
print("\nALL DONE - copy everything from '== rate15-k9-rule' down and send it")
