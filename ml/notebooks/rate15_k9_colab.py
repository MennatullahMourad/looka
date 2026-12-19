"""LOOKA - does the 9-frame model (k9) COUNT blinks per minute better? (paste this whole file into ONE Colab cell)

Three steps, MPEblink VAL only (test is never read), no training:
  1. fps15-k9-001: score val thinned to 15 fps with t2-s9-a07-seed1.pt (ml/blink/eval_fps_mpeblink.py)
     -> looka/models/scores_fps15-k9-001.npz
  2. rate15-k9-001: blinks/min error per person track (ml/blink/eval_blink_rate.py), same protocol as rate15-002
     (--tune: counting rule chosen on one half of the clips, reported on the other) + the FIXED rule the phone
     uses now for the CNN (0.45 / 0.36 / min 2) as the row cnn_phone_rule
  3. rate15-k5-003: the same on the old k5 scores (scores_fps15-001.npz): the tuned rows should repeat rate15-002
     (sanity check) and it adds k5 with the phone rule, so k5 and k9 are compared on the same rule.
Before running
  * Runtime -> Change runtime type -> T4 GPU is faster; CPU also works (slower step 1).
  * Upload the NEW `looka_ml_code.zip` to `My Drive/looka/code/` (replace the old one); the cell checks it.
  * Already on Drive: `looka/models/t2-s9-a07-seed1.pt`, `looka/models/scores_fps15-001.npz`,
    `looka/mpeblink_processed/mediapipe_scores.npz`, `looka/mpeblink_processed/frames/{train,val}`.
Writes JSON run files to `looka/runs/` and one scores .npz to `looka/models/` (numbers only, no images).
Re-running after a crash: the clip copy resumes; a step whose run file already exists is skipped.
"""
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

from google.colab import drive

CHECKPOINT = "t2-s9-a07-seed1.pt"
PHONE_RULE = "0.45,0.36,2"  # CnnBlinkDetector today (k5-tuned, BlinkCountRule.K5_TUNED)

drive.mount("/content/drive")
LOOKA = Path("/content/drive/MyDrive/looka")
CODE = Path("/content/code")
shutil.rmtree(CODE, ignore_errors=True)
with zipfile.ZipFile(LOOKA / "code" / "looka_ml_code.zip") as zf:
    zf.extractall(CODE)
    COMMIT = zf.comment.decode().strip()[:7] or "unknown"
sys.path.insert(0, str(CODE))
if "--phone-rule" not in (CODE / "ml" / "blink" / "eval_blink_rate.py").read_text():
    raise SystemExit("the code zip on Drive is too old: upload the new looka_ml_code.zip, then run again")
print("code commit:", COMMIT)
print(subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout if shutil.which("nvidia-smi") else "no GPU: running on CPU (slower)")

from ml.blink import eval_blink_rate, eval_fps_mpeblink  # noqa: E402

SRC = LOOKA / "mpeblink_processed" / "frames"
LOCAL = Path("/content/frames")
RUNS = LOOKA / "runs"
MODELS = LOOKA / "models"
FPS_FILE = LOOKA / "mpeblink_processed" / "mediapipe_scores.npz"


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


def done(run_id: str) -> bool:
    if (RUNS / f"{run_id}.json").exists():
        print(f"\n== {run_id}: already done (looka/runs/{run_id}.json), skipped ==")
        return True
    print(f"\n== {run_id} ==")
    return False


# train is needed only for the mp_temporal reference fitted in step 1
for split in ("train", "val"):
    copy_split(split)

# 1. k9 scores at 15 fps
if not done("fps15-k9-001"):
    eval_fps_mpeblink.main([
        "--frames", str(LOCAL), "--fps-file", str(FPS_FILE), "--checkpoint", str(MODELS / CHECKPOINT),
        "--target-fps", "15", "--run-id", "fps15-k9-001", "--commit", COMMIT,
        "--runs-dir", str(RUNS), "--out-dir", str(MODELS),
    ])

# 2. k9 blinks/min error; 3. k5 on the same rule (sanity check vs rate15-002)
for run_id, scores in (("rate15-k9-001", "scores_fps15-k9-001.npz"), ("rate15-k5-003", "scores_fps15-001.npz")):
    if not done(run_id):
        eval_blink_rate.main([
            "--scores", str(MODELS / scores), "--frames", str(LOCAL), "--fps-file", str(FPS_FILE),
            "--run-id", run_id, "--commit", COMMIT, "--runs-dir", str(RUNS),
            "--tune", "--phone-rule", PHONE_RULE,
        ])

print("\nALL DONE - copy everything from '== fps15-k9-001' down and send it")
