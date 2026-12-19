"""LOOKA - child-domain audit on FairFace (paste this whole file into ONE Colab cell). CPU is enough (~10-20 min).

Needs the code zip on Drive (`My Drive/looka/code/looka_ml_code.zip`) made WITH ml/distance:
  git archive -o looka_ml_code.zip HEAD ml/__init__.py ml/common ml/blink ml/quality ml/distance ml/manifests/mrl_split.json
Before running: read FairFace's official licence (github.com/joojs/fairface) and write it in docs/DATASETS.md.
Images are processed in memory only; only the numbers are saved (Drive looka/runs/<RUN_ID>.json).
"""
import json
import subprocess
import sys
import zipfile
from pathlib import Path

from google.colab import drive

RUN_ID = "fairface-001"
PER_GROUP = 1500  # images per age group (3-9, 10-19, 20-59); lower it if it is too slow

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "mediapipe", "datasets"], check=True)
drive.mount("/content/drive")
LOOKA = Path("/content/drive/MyDrive/looka")
CODE = Path("/content/code")
with zipfile.ZipFile(LOOKA / "code" / "looka_ml_code.zip") as zf:
    zf.extractall(CODE)
    COMMIT = zf.comment.decode().strip()[:7] or "unknown"
sys.path.insert(0, str(CODE))
if not (CODE / "ml" / "quality" / "fairface_audit.py").exists() or not (CODE / "ml" / "distance" / "iris_px.py").exists():
    raise SystemExit("the code zip has no ml/quality/fairface_audit.py or ml/distance: make it again with the command above")
print("code commit:", COMMIT)

MODEL = Path("/content/face_landmarker.task")
if not MODEL.exists():
    subprocess.run(["wget", "-q", "-O", str(MODEL),
                    "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"], check=True)

from ml.quality import fairface_audit as fa  # noqa: E402

summary = fa.run(str(MODEL), per_group=PER_GROUP)
summary["run_id"], summary["commit"] = RUN_ID, COMMIT
(LOOKA / "runs").mkdir(exist_ok=True)
(LOOKA / "runs" / f"{RUN_ID}.json").write_text(json.dumps(summary, indent=1))
print()
print(fa.table(summary))
print(f"\nsaved {LOOKA / 'runs' / (RUN_ID + '.json')}")
