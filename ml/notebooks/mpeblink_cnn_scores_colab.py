"""LOOKA - score MPEblink eye patches with our blink CNN (paste this whole file into ONE new Colab cell).

Why on Colab: the processed MPEblink patches (5.3 GB) are on Google Drive, not on the laptop.
What it does
  1. loads our checkpoint (ml/checkpoints/<run-id>.pt, copied by hand to Drive `looka/models/`),
  2. for every clip of the chosen splits (default: val only) takes the rows where MediaPipe found the
     labelled face (status 0) - the SAME rows as `mediapipe_scores.npz`, in the same order -
  3. turns each RGB patch into gray exactly like the RT-BENE loader (PIL convert("L"), BOX resize
     only if the size differs), z-scores each patch like `ml/blink/train_cnn.to_input`,
  4. runs the CNN and saves `cnn_scores_<run-id>.npz` next to the inputs on Drive: all the columns of
     the MediaPipe scores file + `cnn_score` (sigmoid, float32) + fps if `mediapipe_scores.npz` has it.
No eye images are written. MPEblink test is scored only if SPLITS includes "test" - do that once,
for the final report (same rule as RT-BENE fold 3).

The model class below MUST stay identical to ml/blink/train_cnn.TinyBlinkCNN:
ml/blink/test_mpeblink_cnn_cell.py checks this (same weights -> same outputs) and the preprocessing.
"""
from __future__ import annotations

import numpy as np
import torch
from PIL import Image
from torch import nn

RUN_ID = "blink-cnn-001"
SPLITS = ("val",)  # add "test" only for the final report
DRIVE = "/content/drive/MyDrive/looka"


# ---- copy of ml/blink/train_cnn.TinyBlinkCNN (keep identical) ----
class TinyBlinkCNN(nn.Module):
    """2-channel (left, right eye) gray patch -> one blink logit; in_ch = 2k for k stacked frames."""

    def __init__(self, width: int = 16, in_ch: int = 2):
        super().__init__()

        def block(cin: int, cout: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Conv2d(cin, cout, 3, padding=1, bias=False),
                nn.BatchNorm2d(cout),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            )

        self.features = nn.Sequential(block(in_ch, width), block(width, 2 * width), block(2 * width, 4 * width))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.2), nn.Linear(4 * width, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x)).squeeze(1)


# ---- preprocessing (same as the RT-BENE loader + train_cnn.to_input) ----
_BOX = getattr(Image, "Resampling", Image).BOX


def to_gray(rgb: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """(N,H,W,3) uint8 RGB -> (N,h,w) uint8 gray; size = (width, height) of the checkpoint."""
    out = []
    for patch in rgb:
        img = Image.fromarray(patch, "RGB").convert("L")
        if img.size != tuple(size):
            img = img.resize(tuple(size), _BOX)
        out.append(np.asarray(img, dtype=np.uint8))
    return np.stack(out) if out else np.zeros((0, size[1], size[0]), np.uint8)


def to_input(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    x = np.stack([left, right], axis=1).astype(np.float32)
    mu = x.mean(axis=(2, 3), keepdims=True)
    sd = x.std(axis=(2, 3), keepdims=True)
    return (x - mu) / np.maximum(sd, 1e-3)


@torch.no_grad()
def score(model: nn.Module, x: np.ndarray, device, batch: int = 4096) -> np.ndarray:
    model.eval()
    out = [torch.sigmoid(model(torch.from_numpy(x[i : i + batch]).to(device))).cpu().numpy() for i in range(0, len(x), batch)]
    return np.concatenate(out).astype(np.float32) if out else np.zeros(0, np.float32)


def clip_rows(z, split: str, clip: str, model, size, device) -> dict[str, np.ndarray]:
    """Status-0 rows of one clip file, with the CNN score. Patches are found through the `img` column."""
    ok = z["status"] == 0
    img = z["img"][ok]
    if (img < 0).any():
        raise ValueError(f"{split}/{clip}: a status-0 row has no patch")
    left = to_gray(z["left"][img], size)
    right = to_gray(z["right"][img], size)
    n = int(ok.sum())
    return {
        "split": np.full(n, split), "clip": np.full(n, f"{split}/{clip}"),
        "person": z["person"][ok], "frame": z["frame"][ok], "blink": z["blink"][ok],
        "bs_left": z["bs_blink_left"][ok], "bs_right": z["bs_blink_right"][ok],
        "eye_w_min": np.minimum(z["eye_w_left"][ok], z["eye_w_right"][ok]),
        "cnn_score": score(model, to_input(left, right), device),
    }


def main() -> None:
    from pathlib import Path

    from google.colab import drive

    drive.mount("/content/drive")
    root = Path(DRIVE)
    ckpt_path = root / "models" / f"{RUN_ID}.pt"
    # our own checkpoint (dict of tensors + width / size / threshold)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    size = tuple(ckpt["size"])
    model = TinyBlinkCNN(ckpt["width"])
    model.load_state_dict(ckpt["state_dict"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    print(f"{RUN_ID}: input {size[0]}x{size[1]}, RT-BENE threshold {ckpt['threshold']:.4f}, device {device}")

    frames = root / "mpeblink_processed" / "frames"
    parts: list[dict[str, np.ndarray]] = []
    for split in SPLITS:
        files = sorted((frames / split).glob("*.npz"))
        print(split, len(files), "clip files")
        for k, fp in enumerate(files, 1):
            with np.load(fp) as z:
                parts.append(clip_rows(z, split, fp.stem, model, size, device))
            if k % 20 == 0:
                print(f"  {k}/{len(files)}")
    out = {key: np.concatenate([p[key] for p in parts]) for key in parts[0]}

    mp_file = root / "mpeblink_processed" / "mediapipe_scores.npz"
    if mp_file.exists():
        with np.load(mp_file) as z:
            if "fps_clip" in z:
                out["fps_clip"], out["fps_value"] = z["fps_clip"], z["fps_value"]
            # same rows, same order as the MediaPipe file? (it was built with the same loop)
            sel = np.isin(z["split"].astype(str), list(SPLITS))
            same = (sel.sum() == len(out["blink"])
                    and np.array_equal(z["clip"][sel].astype(str), out["clip"].astype(str))
                    and np.array_equal(z["frame"][sel], out["frame"])
                    and np.array_equal(z["person"][sel], out["person"]))
            print("rows identical to mediapipe_scores.npz:", bool(same))
    out["rtbene_threshold"] = np.array([ckpt["threshold"]], np.float64)

    dest = root / "mpeblink_processed" / f"cnn_scores_{RUN_ID}.npz"
    np.savez_compressed(dest, **out)
    print(f"rows: {len(out['blink']):,} | blink {100 * out['blink'].mean():.2f} % | saved {dest} ({dest.stat().st_size / 1e6:.1f} MB)")
    print("NaN cnn scores:", int(np.isnan(out["cnn_score"]).sum()))


if __name__ == "__main__":
    main()
