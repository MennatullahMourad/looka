"""Colab cell (paste the whole file into one cell): BlinkLinMulT blinkcnn scores on RLDD v2 (extra teacher, RLDD only).

Decision 2026-12-04: BlinkLinMulT is used only as a teacher on UTA-RLDD (never on MPEblink, RT-BENE or any test
split, never inside the product model). blinkcnn works frame by frame on 64x64 RGB eye crops, so cutting a run into
chunks gives the same scores. Score per row = mean of the two eyes.

Reads   Drive looka/processed/rldd_v2/all/<clip>.npz (status, slot, person, jpg_left/right + offsets)
Writes  Drive looka/processed/rldd_v2/blinkcnn/<clip>.npz: slot, person, p_bcnn for the face-found rows,
        in the same order as ml.blink.score_rldd (sorted by person, then slot). A finished clip is skipped,
        so if the session drops, run the same cell again.
Runtime: GPU if available (faster), CPU also works. Use the same Google account as Drive.
"""
import subprocess
import sys
import time
from pathlib import Path

from google.colab import drive

drive.mount("/content/drive")
LOOKA = Path("/content/drive/MyDrive/looka")
SRC = LOOKA / "processed" / "rldd_v2" / "all"
DEST = LOOKA / "processed" / "rldd_v2" / "blinkcnn"
DEST.mkdir(parents=True, exist_ok=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "blinklinmult[onnx]", "linmult>=2.1", "timm>=1.0", "omniloader>=1.1", "h5py",
                "lightning", "opencv-python-headless"], check=True)  # all imports the blinkcnn (PyTorch) model needs

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from blinklinmult import BlinkDetector  # noqa: E402

CHUNK = 512
files = sorted(p for p in SRC.glob("*.npz") if not p.name.endswith(".part.npz"))
if len(files) != 36:
    raise SystemExit(f"expected 36 RLDD v2 files in {SRC}, found {len(files)}: STOP - send this output to the AI chat")
model = BlinkDetector.from_pretrained("blinkcnn")


def decode(data, off, idx):
    return np.stack([cv2.cvtColor(cv2.imdecode(np.frombuffer(data[off[i]:off[i + 1]].tobytes(), np.uint8), cv2.IMREAD_COLOR),
                                  cv2.COLOR_BGR2RGB) for i in idx])


t_all = time.time()
for n, f in enumerate(files, 1):
    out = DEST / f.name
    if out.exists():
        print(f"{f.stem}: done before, skipped", flush=True)
        continue
    t0 = time.time()
    with np.load(f) as z:
        ok = np.flatnonzero(z["status"] == 0)
        slot, person = z["slot"][ok], z["person"][ok]
        order = np.lexsort((slot, person))
        ok, slot, person = ok[order], slot[order], person[order]
        eyes = []
        for side in ("left", "right"):
            data, off = z[f"jpg_{side}"], z[f"jpg_{side}_off"]
            s = np.empty(len(ok), np.float32)
            for a in range(0, len(ok), CHUNK):
                x = decode(data, off, ok[a:a + CHUNK]).astype(np.float32).transpose(0, 3, 1, 2) / 255.0
                s[a:a + CHUNK] = np.asarray(model.score(x), dtype=np.float32).reshape(-1)
            eyes.append(s)
    p = np.mean(eyes, axis=0).astype(np.float32)
    tmp = DEST / (f.stem + ".part.npz")
    np.savez_compressed(tmp, slot=slot.astype(np.int32), person=person, p_bcnn=p)
    tmp.replace(out)
    print(f"{n}/36 {f.stem}: {len(p)} rows, p>0.5 {100 * np.mean(p > 0.5):.2f} %, {time.time() - t0:.0f} s", flush=True)

done = sorted(DEST.glob("*.npz"))
done = [d for d in done if not d.name.endswith(".part.npz")]
print(f"\n{len(done)}/36 clips scored in {DEST} ({(time.time() - t_all) / 60:.0f} min this run)")
print("ALL DONE" if len(done) == 36 else "NOT COMPLETE - run the cell again")
