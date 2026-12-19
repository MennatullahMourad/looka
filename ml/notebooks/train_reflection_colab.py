"""LOOKA - quality model: big glasses reflection on MRL Eye (paste this whole file into ONE Colab cell).

Runs ml/quality/train_reflection.py: TinyCNN vs a brightness rule vs pixel logistic regression, split by
subject (26 / 6 / 5), val only (test subjects never loaded). Runtime: T4 GPU is faster; CPU works.
MRL images come from ONE of:
  A) `My Drive/looka/data/mrl.zip` - the Kaggle mirror zip (akashshingha850/mrl-eye-dataset), uploaded once; or
  B) the Kaggle API: Colab -> key icon (Secrets) -> add KAGGLE_API_TOKEN (kaggle.com -> Settings -> API ->
     Generate New Token), or the legacy pair KAGGLE_USERNAME + KAGGLE_KEY (from kaggle.json), and switch on
     "Notebook access". The key is never written in code.
The patches are cached once on Drive (`looka/data/mrl_train_val_60x36.npz`, small) so a second run skips this.
The code zip on Drive must include ml/quality (made with the command in the reply, commit "reflection" or later).
"""
import os
import subprocess
import sys
import zipfile
from pathlib import Path

from google.colab import drive

RUN_ID = "refl-001"

drive.mount("/content/drive")
LOOKA = Path("/content/drive/MyDrive/looka")
CODE = Path("/content/code")
with zipfile.ZipFile(LOOKA / "code" / "looka_ml_code.zip") as zf:
    zf.extractall(CODE)
    COMMIT = zf.comment.decode().strip()[:7] or "unknown"
sys.path.insert(0, str(CODE))
if not (CODE / "ml" / "quality" / "train_reflection.py").exists():
    raise SystemExit("the code zip on Drive has no ml/quality: upload the new looka_ml_code.zip, then run again")
print("code commit:", COMMIT)

from ml.quality import mrl_data, train_reflection  # noqa: E402

CACHE = LOOKA / "data" / "mrl_train_val_60x36.npz"
if not CACHE.exists():
    raw = Path("/content/mrl")
    raw.mkdir(exist_ok=True)
    drive_zip = LOOKA / "data" / "mrl.zip"
    if drive_zip.exists():
        print("unzipping MRL from Drive ...")
        with zipfile.ZipFile(drive_zip) as zf:
            zf.extractall(raw)
    else:
        from google.colab import userdata

        def secret(name):
            try:
                return userdata.get(name)
            except Exception:  # missing, or the notebook was not given access
                return None

        token = secret("KAGGLE_API_TOKEN")  # new Kaggle token (Settings -> API -> Generate New Token)
        user, key = secret("KAGGLE_USERNAME"), secret("KAGGLE_KEY")  # legacy key (kaggle.json)
        if token:
            os.environ["KAGGLE_API_TOKEN"] = token
        elif user and key:
            os.environ["KAGGLE_USERNAME"], os.environ["KAGGLE_KEY"] = user, key
        else:
            raise SystemExit("no MRL: put mrl.zip in My Drive/looka/data/, or add the Kaggle secret "
                             "KAGGLE_API_TOKEN (or KAGGLE_USERNAME + KAGGLE_KEY) and switch on 'Notebook access'")
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "kaggle"], check=True)
        subprocess.run(["kaggle", "datasets", "download", "-d", "akashshingha850/mrl-eye-dataset", "-p", str(raw), "--unzip"], check=True)
    print("making 60x36 patches of the train + val subjects (a few minutes) ...")
    mrl_data.cache(raw, CACHE)
print("cache:", CACHE, f"{CACHE.stat().st_size / 1e6:.0f} MB")

train_reflection.main(["--cache", str(CACHE), "--run-id", RUN_ID, "--commit", COMMIT,
                       "--out-dir", str(LOOKA / "models"), "--runs-dir", str(LOOKA / "runs")])
