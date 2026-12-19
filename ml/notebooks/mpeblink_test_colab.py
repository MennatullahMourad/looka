"""LOOKA - MPEblink TEST, the single final run: features only (paste this whole file into ONE Colab cell).

Review gate: Manager OK with changes, 2026-12-14. Run ONCE. Nothing is tuned on these numbers.
1. Downloads MPEblink.zip (Zenodo 7754768, 21.6 GB) to the Colab disk (/content), checks the MD5, lists the test
   members and their file types (nothing else is read).
2. ml/common/blink_features on the TEST split with the SAME settings as train/val (15 fps, 60x36 crops, 64x64 JPEG q85,
   same face_landmarker.task) -> Drive `looka/processed/mpeblink/test/<clip>.npz`. Only each clip's video.mp4 is
   extracted (annotation.json is read in memory) and deleted right after. Resumable: re-run the cell after a disconnect.
3. Size guard after the first 10 clips: stops if the estimate is over BUDGET_GB.
Evaluation runs on the laptop afterwards (ml.blink.counting_eval --split test --allow-test --rules-from counting-002.json).
Before running: upload a NEW looka_ml_code.zip (git archive of the commit that has --allow-test) to My Drive/looka/code/.
"""
import hashlib
import json
import shutil
import subprocess
import sys
import zipfile
from collections import Counter
from pathlib import Path

from google.colab import drive

CONFIRM_OPEN_TEST = False  # set to True only for the single final run
BUDGET_GB = 1.5
ZENODO_URL = "https://zenodo.org/records/7754768/files/MPEblink.zip?download=1"
ZIP_MD5 = "c4a596ba4ebc249c069137aef9eb8811"
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"

if not CONFIRM_OPEN_TEST:
    raise SystemExit("CONFIRM_OPEN_TEST is False: nothing done (the test split stays closed)")

drive.mount("/content/drive")
LOOKA = Path("/content/drive/MyDrive/looka")
CODE, WORK = Path("/content/code"), Path("/content/work")
shutil.rmtree(CODE, ignore_errors=True)
with zipfile.ZipFile(LOOKA / "code" / "looka_ml_code.zip") as zf:
    zf.extractall(CODE)
    COMMIT = zf.comment.decode().strip()[:7] or "unknown"
sys.path.insert(0, str(CODE))
if "allow_test" not in (CODE / "ml" / "common" / "blink_features.py").read_text():
    raise SystemExit("the code zip on Drive is too old (no allow_test): upload the new looka_ml_code.zip, then run again")
print("code commit:", COMMIT)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "mediapipe"], check=True)
for _m in [m for m in sys.modules if m == "ml" or m.startswith("ml.")]:
    del sys.modules[_m]
from ml.common import blink_features as bf  # noqa: E402

WORK.mkdir(exist_ok=True)
MODEL = WORK / "face_landmarker.task"
if not MODEL.exists():
    subprocess.run(["wget", "-q", "-O", str(MODEL), MODEL_URL], check=True)
ZIP = WORK / "MPEblink.zip"
OUT = LOOKA / "processed"
DEST = OUT / "mpeblink" / "test"


def md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def finished() -> list[Path]:
    return [p for p in DEST.glob("*.npz") if not p.name.endswith(".part.npz")] if DEST.exists() else []


if not ZIP.exists() or md5(ZIP) != ZIP_MD5:
    print("downloading MPEblink.zip (21.6 GB) to the Colab disk ...")
    subprocess.run(["wget", "-c", "-q", "--show-progress", "-O", str(ZIP), ZENODO_URL], check=True)
    if md5(ZIP) != ZIP_MD5:
        raise SystemExit("MD5 mismatch: delete /content/work/MPEblink.zip and run again")
print("MD5 ok")

with zipfile.ZipFile(ZIP) as zf:
    members = [n for n in zf.namelist() if n.startswith("MPEblink/test/") and not n.endswith("/")]
kinds = Counter(Path(n).name if Path(n).suffix == ".json" else Path(n).suffix.lower() for n in members)
print(f"test members: {len(members)} files -> {dict(kinds)}")
unexpected = {k for k in kinds if k not in ("annotation.json", ".mp4")}
if unexpected:
    print(f"NOTE: other file types in test (never extracted): {unexpected}")

src = bf.MPEblinkSource(ZIP, allow_test=True)
need = len(list(src.clips("test")))
print(f"test clips: {need} | free Colab disk GB: {round(shutil.disk_usage('/content').free / 1e9, 1)}")
if len(finished()) < need:
    if len(finished()) < 10:
        bf.run(src, "test", OUT, str(MODEL), WORK / "tmp", max_clips=10, jpeg_quality=85)
        mb = sum(p.stat().st_size for p in finished()) / 1e6 / max(len(finished()), 1)
        est = mb * need / 1e3
        print(f"\nSIZE: {mb:.1f} MB/clip -> estimate {est:.2f} GB for {need} test clips")
        if est > BUDGET_GB:
            raise SystemExit(f"estimate over {BUDGET_GB} GB: STOP - paste this output back before going on")
    while True:
        before = len(finished())
        if before >= need:
            break
        bf.run(src, "test", OUT, str(MODEL), WORK / "tmp", max_clips=before + 10, jpeg_quality=85)
        now = len(finished())
        print(f"== PROGRESS test: {now}/{need} clips", flush=True)
        if now == before:
            print("no progress in this batch: STOP - paste this output back", flush=True)
            break
(LOOKA / "runs").mkdir(exist_ok=True)
(LOOKA / "runs" / "mpeblink-test-extract.json").write_text(json.dumps({"commit": COMMIT, "clips": need, "done": len(finished()),
                                                                     "members": dict(kinds)}, indent=1))
print(f"\nALL DONE: {len(finished())}/{need} test clips in looka/processed/mpeblink/test (code {COMMIT}). Paste this output back.")
