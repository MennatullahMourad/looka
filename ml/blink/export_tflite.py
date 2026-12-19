"""Export the blink CNN checkpoint (e.g. mpb-cnn-k5-001.pt) to LiteRT / TensorFlow Lite for the phone.
Needs `pip install ai-edge-torch` (pulls litert-torch + ai-edge-litert; may change the torch version).

What goes into the .tflite (so the Kotlin side stays simple and cannot get the maths wrong):
  input   float32 (1, 2k, 36, 60): RAW gray eye patches, values 0..255. Channel order = frames
          t-(k//2) .. t+(k//2), each [left eye, right eye] (exactly ml/blink/train_mpeblink.batch_input).
          Gray = PIL convert("L") of the RGB crop, resized to 60 x 36 with BOX only if the crop size differs
          (ml/blink/mpeblink_data.to_gray); the crop is ml/scripts/eye_crop.py (same as the phone).
  inside  per-patch z-score (mean / std over each 36 x 60 patch, std >= 1e-3), the CNN, then
          sigmoid(logit - log(pos_weight)) = the calibrated blink score saved in the checkpoint.
  output  float32 (1,): blink score 0..1; blink when score >= threshold (written to the .json).
Note for the phone: a centred window needs k//2 FUTURE frames, so a decision is k//2 frames late
(k=5 at 15 fps: 2 frames = about 0.13 s). Fine for counting blinks per minute.

Checks done here (on the machine that runs this, e.g. Colab - NOT the phone):
  * parity: the .tflite and PyTorch give the same score on random patches and, with --frames, on real
    MPEblink VAL windows (max |difference| printed; must be tiny, e.g. < 1e-4);
  * file size (MB) and a host-CPU latency (median ms) - only a rough number; the real latency is
    measured on the Galaxy A36 later.
Writes <out>.tflite and <out>.json (input layout, threshold, k, checks). Test data is never read.

Usage (Colab): ml/notebooks/export_tflite_colab.py
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch import nn

from ml.blink.train_cnn import TinyBlinkCNN, count_params


class PhoneBlinkModel(nn.Module):
    """Raw gray patches (0..255) in, calibrated blink score out. Same maths as training + scoring."""

    def __init__(self, cnn: nn.Module, logit_offset: float):
        super().__init__()
        self.cnn = cnn
        self.register_buffer("offset", torch.tensor(float(logit_offset)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mu = x.mean(dim=(2, 3), keepdim=True)
        sd = ((x - mu) ** 2).mean(dim=(2, 3), keepdim=True).sqrt()  # = std(unbiased=False)
        z = (x - mu) / torch.clamp(sd, min=1e-3)
        return torch.sigmoid(self.cnn(z) - self.offset)


def load_phone_model(ckpt_path: Path) -> tuple[PhoneBlinkModel, dict]:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cnn = TinyBlinkCNN(ck["width"], in_ch=ck["in_ch"])
    cnn.load_state_dict(ck["state_dict"])
    model = PhoneBlinkModel(cnn, ck.get("logit_offset", 0.0)).eval()
    return model, ck


def reference_scores(model: PhoneBlinkModel, x: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        return model(torch.from_numpy(x.astype(np.float32))).numpy()


def real_windows(frames_dir: Path, k: int, n: int, seed: int = 0) -> np.ndarray:
    """n random MPEblink VAL windows as raw gray (n, 2k, 36, 60) float32 (never test)."""
    from ml.blink import mpeblink_data as md

    va = md.load_split(frames_dir, "val", max_clips=20)
    nbr = md.neighbor_index(va, k)
    idx = np.random.default_rng(seed).choice(len(nbr), size=min(n, len(nbr)), replace=False)
    w = va["patches"][nbr[idx]]  # (n, k, 2, H, W)
    return w.reshape(len(idx), 2 * k, *w.shape[-2:]).astype(np.float32)


def tflite_runner(path: Path):
    try:
        from ai_edge_litert.interpreter import Interpreter
    except ImportError:  # older stacks
        from tensorflow.lite.python.interpreter import Interpreter  # type: ignore
    interp = Interpreter(model_path=str(path))
    interp.allocate_tensors()
    inp, out = interp.get_input_details()[0], interp.get_output_details()[0]

    def run(x: np.ndarray) -> np.ndarray:
        res = []
        for row in x:
            interp.set_tensor(inp["index"], row[None].astype(np.float32))
            interp.invoke()
            res.append(np.asarray(interp.get_tensor(out["index"])).reshape(-1)[0])
        return np.asarray(res, np.float32)

    return run, inp["shape"].tolist()


def main(argv: Sequence[str] | None = None) -> dict:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--out", type=Path, default=None, help="output path without extension (default: next to the checkpoint)")
    p.add_argument("--frames", type=Path, default=None, help="MPEblink frames dir: also check parity on real val windows")
    p.add_argument("--n-check", type=int, default=256)
    p.add_argument("--latency-runs", type=int, default=200)
    a = p.parse_args(argv)

    # only needed here (heavy). The package was renamed: litert-torch (new) / ai-edge-torch (old).
    try:
        import litert_torch as converter
    except ImportError:
        import ai_edge_torch as converter  # type: ignore

    model, ck = load_phone_model(a.checkpoint)
    k, in_ch = int(ck.get("temporal", ck["in_ch"] // 2)), int(ck["in_ch"])
    h, w = 36, 60
    out = a.out or a.checkpoint.with_suffix("")
    out.parent.mkdir(parents=True, exist_ok=True)
    tfl = out.with_suffix(".tflite")

    sample = (torch.rand(1, in_ch, h, w) * 255,)
    converter.convert(model, sample).export(str(tfl))
    size_mb = tfl.stat().st_size / 1e6

    run, shape = tflite_runner(tfl)
    rng = np.random.default_rng(0)
    rand = rng.uniform(0, 255, size=(a.n_check, in_ch, h, w)).astype(np.float32)
    checks = {"random_max_abs_diff": float(np.abs(run(rand) - reference_scores(model, rand)).max())}
    if a.frames is not None:
        real = real_windows(a.frames, k, a.n_check)
        checks["val_windows"] = int(len(real))
        checks["val_max_abs_diff"] = float(np.abs(run(real) - reference_scores(model, real)).max())

    one = rand[:1]
    run(one)  # warm-up
    times = []
    for _ in range(a.latency_runs):
        t0 = time.perf_counter()
        run(one)
        times.append((time.perf_counter() - t0) * 1000)
    host_ms = float(np.median(times))

    meta = {
        "checkpoint": a.checkpoint.name,
        "params": count_params(model.cnn),
        "temporal_k": k,
        "input": {"shape": shape, "dtype": "float32", "values": "raw gray 0..255",
                  "channels": f"frames t-{k // 2}..t+{k // 2}, each [left, right]", "patch": "60 x 36 (w x h), PIL L"},
        "output": "calibrated blink score 0..1 = sigmoid(logit - log(pos_weight))",
        "threshold": float(ck.get("threshold", math.nan)),
        "threshold_note": "best F1 on MPEblink val at the native rate; held at 15 fps (fps15-001)",
        "decision_delay_frames": k // 2,
        "size_mb": round(size_mb, 4),
        "host_cpu_latency_ms_median": round(host_ms, 3),
        "host_note": "measured on the export machine, NOT the phone",
        "checks": checks,
    }
    tfl.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))
    ok = checks["random_max_abs_diff"] < 1e-4 and checks.get("val_max_abs_diff", 0.0) < 1e-4
    print(f"\n{'OK' if ok else 'CHECK FAILED'}: {tfl} ({size_mb:.3f} MB), parity {checks}, host CPU median {host_ms:.2f} ms")
    return meta


if __name__ == "__main__":
    main()
