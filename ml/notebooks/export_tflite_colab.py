"""LOOKA - export a blink CNN checkpoint (k5 or k9) to .tflite for the phone (paste this whole file into ONE Colab cell).

Runs ml/blink/export_tflite.py: converts `My Drive/looka/models/mpb-cnn-k5-001.pt`, checks that the
.tflite gives the same scores as PyTorch (random patches + 256 real MPEblink VAL windows), prints the
size and a rough host-CPU time, and writes `mpb-cnn-k5-001.tflite` + `.json` next to the checkpoint.
The real speed is measured on the Galaxy A36 later. Test data is never read.
Before running: a NEW Colab session is best (the install below can change the torch version), CPU is
enough. The code zip on Drive must be from commit "export_tflite" or later (the cell checks).
"""
import os
import subprocess
import sys
import zipfile
from pathlib import Path

from google.colab import drive

CHECKPOINT = "mpb-cnn-k5-001.pt"  # 2026-12-01: the best T2 student is "t2-s9-a07-seed1.pt" (k=9)

drive.mount("/content/drive")
LOOKA = Path("/content/drive/MyDrive/looka")
CODE = Path("/content/code")
with zipfile.ZipFile(LOOKA / "code" / "looka_ml_code.zip") as zf:
    zf.extractall(CODE)
    COMMIT = zf.comment.decode().strip()[:7] or "unknown"
if not (CODE / "ml" / "blink" / "export_tflite.py").exists():
    raise SystemExit("the code zip on Drive is too old: upload the new looka_ml_code.zip, then run again")
print("code commit:", COMMIT)

print("installing ai-edge-torch (1-3 min) ...")
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ai-edge-torch"], check=True)

# a fresh Python process, so the newly installed torch / converter are the ones used
r = subprocess.run(
    [sys.executable, "-m", "ml.blink.export_tflite",
     "--checkpoint", str(LOOKA / "models" / CHECKPOINT),
     "--frames", str(LOOKA / "mpeblink_processed" / "frames")],
    cwd=CODE, env={**os.environ, "PYTHONPATH": str(CODE)}, capture_output=True, text=True,
)
print(r.stdout[-6000:])
if r.returncode != 0:
    print(r.stderr[-6000:])
    raise SystemExit("export failed - check the error above")
print("files on Drive:", sorted(p.name for p in (LOOKA / "models").glob(CHECKPOINT.replace(".pt", ".*"))))
