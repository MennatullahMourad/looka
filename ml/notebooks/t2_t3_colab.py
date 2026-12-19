"""LOOKA - T2 (teachers + distillation) and T3 (calibration) on MPEblink (paste into ONE Colab cell).

Before running
  * Runtime -> Change runtime type -> T4 GPU.
  * On the laptop make the code zip from the repo (exact commit, no data):
        git archive -o looka_ml_code.zip HEAD ml/__init__.py ml/common ml/blink
    and upload it to Drive `My Drive/looka/code/looka_ml_code.zip`. Put the commit hash below.
  * MPEblink frames are already on Drive (`looka/mpeblink_processed/frames`, prepared 2026-11-03).

STEP chooses what runs (one step per Colab run, each writes on Drive so a disconnect loses little):
  "smoke"     all stages on 10 clips, 1 epoch (minutes) - run this first
  "t3-phone"  T3 on the CURRENT phone model's val scores (cnn_scores_mpb-cnn-k5-001.npz): no training
  "teachers"  the 3 teachers (the long one: roughly 3x the time of one mpb-cnn-k5 run)
  "students"  control (alpha 0) and KD (alpha 0.7), 3 seeds each, then T3 on the best KD student
  "students-k9"  the same with a 9-frame student (the k=9 teacher was the best one in t2-001)
After a disconnect: upload the NEW code zip, set RESUME = True and run the same STEP again: finished teachers /
seeds are skipped (each one is saved on Drive when it finishes). Do not use RESUME for a new run.
Copy the printed results into the experiment log. MPEblink test is never read.
"""
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

from google.colab import drive

COMMIT = "PUT-THE-HASH-HERE"  # git rev-parse --short HEAD on the laptop when the zip was made
STEP = "smoke"
TEACHERS_ID = "t2-001"
RESUME = False  # True after a disconnect: keeps the teachers / seeds that already finished (code from 2026-11-30 05:30 on)

drive.mount("/content/drive")
LOOKA = Path("/content/drive/MyDrive/looka")
CODE = Path("/content/code")
with zipfile.ZipFile(LOOKA / "code" / "looka_ml_code.zip") as zf:
    zf.extractall(CODE)
sys.path.insert(0, str(CODE))
print(subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout if shutil.which("nvidia-smi") else "no GPU: running on CPU (slower)")

from ml.blink import calibrate, distill_mpeblink  # noqa: E402

# Reading thousands of small files straight from Drive can drop the Drive connection
# ("[Errno 107] Transport endpoint is not connected", 2026-11-30). So the frames are copied ONCE to the
# Colab disk (fast, and later steps in the same runtime reuse the copy); a dropped connection is retried.
import time  # noqa: E402

SRC = LOOKA / "mpeblink_processed" / "frames"
FRAMES = Path("/content/frames")


def copy_frames(src: Path, dst: Path, tries: int = 5) -> None:
    for split in ("train", "val"):  # test is never read, so it is not copied
        files = sorted((src / split).glob("*.npz"))
        (dst / split).mkdir(parents=True, exist_ok=True)
        todo = [f for f in files if not (dst / split / f.name).exists() or (dst / split / f.name).stat().st_size != f.stat().st_size]
        print(f"{split}: {len(files)} clips, {len(todo)} to copy")
        for i, f in enumerate(todo, 1):
            for attempt in range(1, tries + 1):
                try:
                    shutil.copyfile(f, dst / split / (f.name + ".part"))
                    (dst / split / (f.name + ".part")).rename(dst / split / f.name)
                    break
                except OSError as e:
                    print(f"  {f.name}: {e} - remount and retry {attempt}/{tries}")
                    time.sleep(5)
                    drive.mount("/content/drive", force_remount=True)
            else:
                raise RuntimeError(f"could not copy {f}")
            if i % 50 == 0:
                print(f"  {i}/{len(todo)}")


if STEP != "t3-phone":  # T3 on the phone model reads one scores file only
    t_copy = time.time()
    copy_frames(SRC, FRAMES)
    print(f"frames on the Colab disk in {time.time() - t_copy:.0f} s")
MODELS = LOOKA / "models"
COMMON = ["--frames", str(FRAMES), "--out-dir", str(MODELS), "--runs-dir", str(LOOKA / "runs"), "--commit", COMMIT]

if STEP == "smoke":
    distill_mpeblink.main(["teachers", "--run-id", "t2-smoke", "--epochs", "1", "--max-clips", "10", *COMMON])
    distill_mpeblink.main(["student", "--run-id", "t2-s-smoke", "--teachers", str(MODELS / "t2_teachers_t2-smoke.npz"),
                           "--epochs", "1", "--max-clips", "10", *COMMON])
    print("\nsmoke OK - delete looka/runs/t2-smoke*.json if you want to reuse the ids")
elif STEP == "t3-phone":
    calibrate.main(["--scores", str(MODELS / "cnn_scores_mpb-cnn-k5-001.npz"), "--max-error", "0.05"])
elif STEP == "teachers":
    distill_mpeblink.main(["teachers", "--run-id", TEACHERS_ID, *COMMON, *(["--resume"] if RESUME else [])])
elif STEP == "students":
    tfile = str(MODELS / f"t2_teachers_{TEACHERS_ID}.npz")
    more = ["--resume"] if RESUME else []
    control = distill_mpeblink.main(["student", "--run-id", "t2-s-a0", "--teachers", tfile, "--alpha", "0", "--seeds", "0", "1", "2", *COMMON, *more])
    kd = distill_mpeblink.main(["student", "--run-id", "t2-s-a07", "--teachers", tfile, "--alpha", "0.7", "--seeds", "0", "1", "2", *COMMON, *more])
    print(f"\nPR-AUC control {control['pr_auc_mean']:.3f} ± {control['pr_auc_sd']:.3f}  vs  KD {kd['pr_auc_mean']:.3f} ± {kd['pr_auc_sd']:.3f}")
    print("A KD gain smaller than the seed spread is not a gain.")
    best = max(kd["per_seed"], key=lambda r: r["pr_auc"])["seed"]
    print(f"\n---- T3 on the KD student, seed {best} ----")
    calibrate.main(["--scores", str(MODELS / f"cnn_scores_t2-s-a07-seed{best}.npz"), "--max-error", "0.05"])
elif STEP == "students-k9":
    tfile = str(MODELS / f"t2_teachers_{TEACHERS_ID}.npz")
    more = ["--resume"] if RESUME else []
    k9 = ["--student-k", "9"]
    control = distill_mpeblink.main(["student", "--run-id", "t2-s9-a0", "--teachers", tfile, "--alpha", "0", "--seeds", "0", "1", "2", *k9, *COMMON, *more])
    kd = distill_mpeblink.main(["student", "--run-id", "t2-s9-a07", "--teachers", tfile, "--alpha", "0.7", "--seeds", "0", "1", "2", *k9, *COMMON, *more])
    print(f"\nk=9 student: PR-AUC control {control['pr_auc_mean']:.3f} ± {control['pr_auc_sd']:.3f}  vs  KD {kd['pr_auc_mean']:.3f} ± {kd['pr_auc_sd']:.3f}")
    best = max(kd["per_seed"], key=lambda r: r["pr_auc"])["seed"]
    print(f"\n---- T3 on the k=9 KD student, seed {best} ----")
    calibrate.main(["--scores", str(MODELS / f"cnn_scores_t2-s9-a07-seed{best}.npz"), "--max-error", "0.05"])
else:
    raise SystemExit(f"unknown STEP {STEP}")
