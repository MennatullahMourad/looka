"""LOOKA - fair 5-frame MediaPipe baseline vs mpb-cnn-k5-001 on MPEblink val (paste into ONE Colab cell).

Needs: the NEW code zip on Drive `looka/code/looka_ml_code.zip` (make it again on the laptop after
git pull), and `looka/models/cnn_scores_mpb-cnn-k5-001.npz` from the training run. CPU is enough.
MPEblink test is never read.
"""
import sys
import zipfile
from pathlib import Path

from google.colab import drive

COMMIT = "PUT-THE-HASH-HERE"
drive.mount("/content/drive")
LOOKA = Path("/content/drive/MyDrive/looka")
CODE = Path("/content/code")
with zipfile.ZipFile(LOOKA / "code" / "looka_ml_code.zip") as zf:
    zf.extractall(CODE)
sys.path.insert(0, str(CODE))
for name in [m for m in sys.modules if m == "ml" or m.startswith("ml.")]:
    del sys.modules[name]  # use the new zip, not code imported by an earlier cell

from ml.blink import baseline_mediapipe_temporal  # noqa: E402

baseline_mediapipe_temporal.main([
    "--frames", str(LOOKA / "mpeblink_processed" / "frames"),
    "--cnn-scores", str(LOOKA / "models" / "cnn_scores_mpb-cnn-k5-001.npz"),
    "--run-id", "mp-temporal-001", "--runs-dir", str(LOOKA / "runs"), "--commit", COMMIT,
])
