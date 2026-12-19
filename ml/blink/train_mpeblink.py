"""Blink CNN trained on MPEblink train, judged on MPEblink val against MediaPipe (runs on Colab).

Why: blink-cnn-002 (RT-BENE only) is no better than MediaPipe on MPEblink val (cmp-001): PR-AUC
0.084 vs 0.091. The visual check showed varied faces, small / dark eyes and eyes looking down
labelled "open". So we (1) train on MPEblink's own train split, and (2) try a TEMPORAL input:
k consecutive frames (k=1 single frame, k=5 about 0.2 s at 24 fps) given as 2k channels.

Protocol
  * train = MPEblink train clips, validation = MPEblink val clips (official splits). Test is never
    read here. Caveat: MPEblink clips come from movies; whether the same actor is in train and val
    is NOT verified -> state it next to every number.
  * best epoch (EMA weights) and threshold chosen on val -> val numbers optimistic.
  * training rows can be limited to eyes >= --min-eye-px; validation always keeps every status-0
    row, so the scores file has exactly the rows of mediapipe_scores.npz and
    ml/blink/compare_mpeblink.py compares on the same frames.
  * weighted BCE (pos_weight = open / blink); the saved score is sigmoid(logit - log(pos_weight)),
    which undoes the weighting's push towards 1 (same ranking, so PR-AUC is unchanged) and gives a
    threshold that is not stuck at 0.999.
  * EMA of the weights (decay 0.999) to calm the epoch-to-epoch jumps seen in blink-cnn-002.

Usage on Colab (code copied to Drive, see the cell ml/notebooks/train_mpeblink_colab.py):
    main(["--frames", ".../mpeblink_processed/frames", "--temporal", "5", "--run-id", "mpb-cnn-k5-001"])
Writes: <runs-dir>/<run-id>.json, <out-dir>/<run-id>.pt and <out-dir>/cnn_scores_<run-id>.npz (val).
"""
from __future__ import annotations

import argparse
import math
import time
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch import nn
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

from ml.blink import mpeblink_data as md
from ml.blink.train_cnn import TinyBlinkCNN, augment, count_params
from ml.common import metrics as m
from ml.common.runlog import RunLogger


def batch_input(patches: np.ndarray, nbr: np.ndarray, idx: np.ndarray, device) -> torch.Tensor:
    """Rows `idx` -> (B, 2k, H, W) float32 on `device`, each eye patch z-scored on its own."""
    x = torch.from_numpy(patches[nbr[idx]]).to(device, non_blocking=True).float()  # (B, k, 2, H, W)
    b, k, two, h, w = x.shape
    x = x.reshape(b, k * two, h, w)
    mu = x.mean(dim=(2, 3), keepdim=True)
    sd = x.std(dim=(2, 3), keepdim=True, unbiased=False)
    return (x - mu) / sd.clamp_min(1e-3)


@torch.no_grad()
def predict_logits(model: nn.Module, patches, nbr, device, batch: int = 4096) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(nbr), batch):
        idx = np.arange(i, min(i + batch, len(nbr)))
        out.append(model(batch_input(patches, nbr, idx, device)).float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0, np.float32)


def train(tr: dict, va: dict, *, k: int, epochs: int, batch: int, lr: float, width: int, seed: int,
          patience: int, min_eye_px: float, device, log=print) -> tuple[nn.Module, dict]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    nbr_tr, nbr_va = md.neighbor_index(tr, k), md.neighbor_index(va, k)
    use = np.flatnonzero(tr["eye_w_min"] >= min_eye_px)  # windows may still use smaller neighbours
    y_tr = tr["blink"].astype(np.float32)
    n_pos = max(1, int(y_tr[use].sum()))
    pos_weight = (len(use) - n_pos) / n_pos

    model = TinyBlinkCNN(width, in_ch=2 * k).to(device)
    ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(0.999), use_buffers=True)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight, device=device))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    steps = epochs * math.ceil(len(use) / batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=max(1, steps))
    y_va = va["blink"].astype(int)
    yt = torch.from_numpy(y_tr)
    best = {"pr_auc": -1.0, "epoch": 0, "state": None}
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        order = use[torch.randperm(len(use), generator=gen).numpy()]
        total, t0 = 0.0, time.time()
        for i in range(0, len(order), batch):
            idx = order[i : i + batch]
            xb = augment(batch_input(tr["patches"], nbr_tr, idx, device), gen)
            yb = yt[idx].to(device)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            sched.step()
            ema.update_parameters(model)
            total += float(loss.detach()) * len(idx)
        ap = m.average_precision(y_va, predict_logits(ema.module, va["patches"], nbr_va, device))
        history.append({"epoch": epoch, "train_loss": total / len(order), "val_pr_auc": ap})
        log(f"  epoch {epoch:2d}  loss {total / len(order):.4f}  val PR-AUC (EMA) {ap:.3f}  {time.time() - t0:.0f} s")
        if ap > best["pr_auc"]:
            best = {"pr_auc": ap, "epoch": epoch, "state": {n: v.detach().cpu().clone() for n, v in ema.module.state_dict().items()}}
        elif epoch - best["epoch"] >= patience:
            log(f"  early stop: no gain for {patience} epochs")
            break
    final = TinyBlinkCNN(width, in_ch=2 * k).to(device)
    final.load_state_dict(best["state"])
    return final, {"best_epoch": best["epoch"], "history": history, "pos_weight": pos_weight,
                   "train_rows": int(len(use)), "train_blink_share": float(y_tr[use].mean())}


def main(argv: Sequence[str] | None = None) -> dict:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--frames", type=Path, required=True, help=".../mpeblink_processed/frames")
    p.add_argument("--run-id", required=True)
    p.add_argument("--temporal", type=int, default=1, help="k consecutive frames (odd): 1, 5, 7 ...")
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--width", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--patience", type=int, default=4)
    p.add_argument("--min-eye-px", type=float, default=0.0, help="train only on rows whose smaller eye box >= this")
    p.add_argument("--max-clips", type=int, default=None, help="quick smoke run on fewer clips per split")
    p.add_argument("--out-dir", type=Path, default=None, help="checkpoint + scores file (default: next to --frames)")
    p.add_argument("--runs-dir", type=Path, default=None)
    p.add_argument("--commit", default=None, help="git hash of the code copied to Colab (no git there)")
    a = p.parse_args(argv)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = a.out_dir or a.frames.parent
    run = RunLogger(a.run_id, runs_dir=a.runs_dir, commit=a.commit, data_version=f"MPEblink (Zenodo 7754768) status-0 rows, train / val official splits, 60x36 gray")
    if run.path.exists():
        raise FileExistsError(f"{run.path} already exists - choose a new --run-id")

    t0 = time.time()
    tr = md.load_split(a.frames, "train", max_clips=a.max_clips)
    va = md.load_split(a.frames, "val", max_clips=a.max_clips)
    print(f"train {len(tr['blink']):,} rows ({100 * tr['blink'].mean():.2f} % blink), val {len(va['blink']):,} "
          f"({100 * va['blink'].mean():.2f} %), {time.time() - t0:.0f} s, device {device}")

    t1 = time.time()
    model, info = train(tr, va, k=a.temporal, epochs=a.epochs, batch=a.batch, lr=a.lr, width=a.width, seed=a.seed,
                        patience=a.patience, min_eye_px=a.min_eye_px, device=device)
    offset = math.log(info["pos_weight"])
    logits = predict_logits(model, va["patches"], md.neighbor_index(va, a.temporal), device)
    score = (1.0 / (1.0 + np.exp(-(logits - offset)))).astype(np.float32)
    y_va = va["blink"].astype(int)
    thr, _ = m.best_f1_threshold(y_va, score)
    res = dict(m.frame_metrics(y_va, (score >= thr).astype(int)))
    res["pr_auc"] = m.average_precision(y_va, score)
    res["threshold"] = thr
    print(f"\nMPEblink val, best epoch {info['best_epoch']}, threshold {thr:.3f}: F1 {res['f1']:.3f}  "
          f"precision {res['precision']:.3f}  recall {res['recall']:.3f}  PR-AUC {res['pr_auc']:.3f}")
    print("  compare on the same rows: MediaPipe val PR-AUC 0.091 (mp-001); run ml/blink/compare_mpeblink.py for the full table")

    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = out_dir / f"{a.run_id}.pt"
    torch.save({"state_dict": model.state_dict(), "width": a.width, "in_ch": 2 * a.temporal, "temporal": a.temporal,
                "size": (60, 36), "threshold": thr, "logit_offset": offset}, ckpt)
    scores = out_dir / f"cnn_scores_{a.run_id}.npz"
    extra = {}
    mp_file = a.frames.parent / "mediapipe_scores.npz"  # clip fps, for false alarms per minute
    if mp_file.exists():
        with np.load(mp_file) as z:
            if "fps_clip" in z:
                extra = {"fps_clip": z["fps_clip"], "fps_value": z["fps_value"]}
    np.savez_compressed(scores, **{k: v for k, v in va.items() if k != "patches"}, cnn_score=score,
                        rtbene_threshold=np.array([float("nan")]), **extra)

    run.config.update({"script": "ml/blink/train_mpeblink.py", "model": "TinyBlinkCNN", "params": count_params(model),
                       "temporal_k": a.temporal, "epochs_max": a.epochs, "best_epoch": info["best_epoch"], "batch": a.batch,
                       "lr": a.lr, "width": a.width, "seed": a.seed, "min_eye_px_train": a.min_eye_px,
                       "train_rows": info["train_rows"], "pos_weight": round(info["pos_weight"], 2), "ema": 0.999,
                       "device": str(device), "train_seconds": round(time.time() - t1), "max_clips": a.max_clips})
    run.log_metrics("val", res)
    run.log_metrics("history", {f"epoch{h['epoch']}": round(h["val_pr_auc"], 4) for h in info["history"]})
    note = "MPEblink val; best epoch and threshold chosen on val (optimistic); test not read; actor overlap train/val not verified"
    if a.max_clips:
        note = f"SMOKE RUN ({a.max_clips} clips per split) - " + note
    run.add_note(note)
    print(f"\nsaved {run.save()}, {ckpt}, {scores}")
    print(run.to_markdown_row(keys=["val.f1", "val.pr_auc"], config_keys=["temporal_k", "params", "best_epoch", "min_eye_px_train", "device"]))
    return res


if __name__ == "__main__":
    main()
