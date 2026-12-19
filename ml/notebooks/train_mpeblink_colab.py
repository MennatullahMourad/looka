"""LOOKA - train the blink CNN on MPEblink train, judge on MPEblink val (paste into ONE Colab cell).

Before running
  * Runtime -> Change runtime type -> T4 GPU (CPU works but is much slower).
  * On the laptop make the code zip from the repo (exact commit, no data):
        git archive -o looka_ml_code.zip HEAD ml/__init__.py ml/common ml/blink
    and upload it to Drive `My Drive/looka/code/looka_ml_code.zip`. Put the commit hash below.
Set RUNS below: first the smoke run alone, then the real runs. Each run writes on Drive
`looka/runs/<run-id>.json`, `looka/models/<run-id>.pt` and `looka/models/cnn_scores_<run-id>.npz`,
then prints the comparison with MediaPipe on the SAME val rows. MPEblink test is never read.
"""
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

from google.colab import drive

COMMIT = "PUT-THE-HASH-HERE"  # git rev-parse --short HEAD on the laptop when the zip was made
RUNS = [
    # (run-id, extra arguments)
    ("mpb-smoke-001", ["--temporal", "5", "--epochs", "1", "--max-clips", "10"]),
    # after the smoke run works, replace the line above with these two:
    # ("mpb-cnn-k1-001", ["--temporal", "1"]),
    # ("mpb-cnn-k5-001", ["--temporal", "5"]),
]

drive.mount("/content/drive")
LOOKA = Path("/content/drive/MyDrive/looka")
CODE = Path("/content/code")
with zipfile.ZipFile(LOOKA / "code" / "looka_ml_code.zip") as zf:
    zf.extractall(CODE)
sys.path.insert(0, str(CODE))
print(subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout if shutil.which("nvidia-smi") else "no GPU: running on CPU (slower)")

from ml.blink import compare_mpeblink, train_mpeblink  # noqa: E402

FRAMES = LOOKA / "mpeblink_processed" / "frames"
for run_id, extra in RUNS:
    print(f"\n==================== {run_id} ====================")
    train_mpeblink.main(["--frames", str(FRAMES), "--run-id", run_id, "--commit", COMMIT,
                         "--out-dir", str(LOOKA / "models"), "--runs-dir", str(LOOKA / "runs"), *extra])
    scores = LOOKA / "models" / f"cnn_scores_{run_id}.npz"
    print(f"\n---- {run_id} vs MediaPipe on the same MPEblink val rows ----")
    compare_mpeblink._print(compare_mpeblink.run(scores, None, final=False, min_eye_px=20, n_boot=500))
