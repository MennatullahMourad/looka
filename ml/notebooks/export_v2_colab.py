"""LOOKA - export blink v2 for the phone (paste this whole file into ONE Colab cell; a NEW session, CPU is enough).

Runs ml/blink/export_student_v2.py and ml/blink/blink_v2_fixtures.py:
  * converts the student checkpoint into blink_v2_eye.tflite + blink_v2_temporal.tflite (split: the eye model runs
    once per frame, the temporal model on the last 32 embeddings),
  * checks they give the same probabilities as PyTorch (random + real MPEblink VAL windows, max diff <= 1e-4),
  * writes blink_v2.json (inputs, feature recipe, window rules, counting rule, approved_for_main, checks),
    blink_v2_parity.json (synthetic windows + a synthetic 300-frame feature sequence), blink_v2_counting_fixture.json and
    blink_v2_landmarks_fixture.json (all fixtures synthetic: no face images or research data, they can go into git),
  into Drive `looka/models/blink_v2/`. Test data is never read.
Before running, on Drive `looka/models/`: the checkpoint (CHECKPOINT) and the counting run json (COUNTING_JSON),
both copied from the laptop (ml/checkpoints/, ml/runs/). The code zip must contain export_student_v2.py.
"""
import os
import subprocess
import sys
import zipfile
from pathlib import Path

from google.colab import drive

CHECKPOINT = "student-v2-base-soft-001.pt"
COUNTING_JSON = "counting-001.json"
MODEL_NAME = "base_soft"  # the name of this model in the counting json

drive.mount("/content/drive")
LOOKA = Path("/content/drive/MyDrive/looka")
CODE = Path("/content/code")
with zipfile.ZipFile(LOOKA / "code" / "looka_ml_code.zip") as zf:
    zf.extractall(CODE)
    COMMIT = zf.comment.decode().strip()[:7] or "unknown"
if not (CODE / "ml" / "blink" / "export_student_v2.py").exists():
    raise SystemExit("the code zip on Drive is too old: upload the new looka_ml_code.zip, then run again")
for f in (LOOKA / "models" / CHECKPOINT, LOOKA / "models" / COUNTING_JSON, LOOKA / "processed" / "mpeblink" / "val"):
    if not f.exists():
        raise SystemExit(f"missing on Drive: {f}")
print("code commit:", COMMIT)
print("installing litert-torch (1-3 min) ...")
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "litert-torch"], check=True)

OUT = LOOKA / "models" / "blink_v2"
env = {**os.environ, "PYTHONPATH": str(CODE)}
r = subprocess.run([sys.executable, "-m", "ml.blink.export_student_v2", "--checkpoint", str(LOOKA / "models" / CHECKPOINT),
                    "--counting-json", str(LOOKA / "models" / COUNTING_JSON), "--model", MODEL_NAME,
                    "--mpeblink", str(LOOKA / "processed" / "mpeblink"), "--out", str(OUT), "--commit", COMMIT],
                   cwd=CODE, env=env, capture_output=True, text=True)
print(r.stdout[-5000:])
if r.returncode != 0:
    print(r.stderr[-4000:])
    raise SystemExit("export failed: paste this output back")
r = subprocess.run([sys.executable, "-m", "ml.blink.blink_v2_fixtures", "--counting-json", str(LOOKA / "models" / COUNTING_JSON),
                    "--model", MODEL_NAME, "--out", str(OUT / "blink_v2_counting_fixture.json"),
                    "--landmarks-out", str(OUT / "blink_v2_landmarks_fixture.json")],
                   cwd=CODE, env=env, capture_output=True, text=True)
print(r.stdout[-2000:])
if r.returncode != 0:
    print(r.stderr[-3000:])
    raise SystemExit("fixture failed: paste this output back")
print("files:", sorted(p.name for p in OUT.iterdir()))
print("ALL DONE - paste the output from the first '{' down (or from 'OK' / 'CHECK FAILED')")
