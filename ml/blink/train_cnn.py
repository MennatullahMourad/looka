"""First blink CNN on RT-BENE eye patches (blink-cnn-001): a small 2-eye CNN vs the baselines.

Why this model: it has to run on the phone at ~15 fps next to MediaPipe, so it starts tiny
(~30k parameters). It sees BOTH eyes (left + right patch as 2 input channels, like the
pixel_lr baseline) because both eyes blink together. If it cannot clearly beat pixel_lr
(blink-001: F1 0.369 / PR-AUC 0.283 on fold 2), it is not worth its size.

Protocol (same as ml/blink/baseline_pixels.py; PROJECT.md 2026-10-23)
  * train on folds 0+1, validate on fold 2; **fold 3 is never read** (ml.common.rt_bene refuses it),
  * subject-wise folds as published; label 0.5 dropped by the loader,
  * class imbalance (~1 blink per 22 open frames): weighted BCE (pos_weight = n_open / n_blink),
  * best epoch and decision threshold are both chosen on fold 2 -> the fold-2 numbers are
    optimistic; the final number comes later from a retrain on 0+1+2 and one run on fold 3,
  * light augmentation on train only (brightness / contrast jitter, small shifts) because
    phone lighting differs from RT-BENE's lab,
  * seeds fixed; device = CUDA if available, else CPU (never assume a GPU).

Input: 60x36 gray patches by default (--size 60 36); 30x18 is faster for a smoke run.

Usage (from the repo root):
    python -m ml.blink.train_cnn --max-subjects-per-fold 1 --epochs 1 --run-id smoke-cnn-001   # quick check
    python -m ml.blink.train_cnn --run-id blink-cnn-001                                         # real run
Writes ml/runs/<run-id>.json and ml/checkpoints/<run-id>.pt (both gitignored) and prints a row
for the Experiment log in PROJECT.md.
"""
from __future__ import annotations

import argparse
import hashlib
import time
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch import nn

from ml.common import metrics as m
from ml.common import rt_bene
from ml.common.runlog import REPO_ROOT, RunLogger

TRAIN_FOLDS = (0, 1)
VAL_FOLDS = (2,)


# ------------------------------------------------------------------ model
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


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


# ------------------------------------------------------------------ data
def to_input(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """(N,H,W) uint8 x2 -> (N,2,H,W) float32, each patch z-scored on its own (as pixel_lr)."""
    x = np.stack([left, right], axis=1).astype(np.float32)
    mu = x.mean(axis=(2, 3), keepdims=True)
    sd = x.std(axis=(2, 3), keepdims=True)
    return (x - mu) / np.maximum(sd, 1e-3)


def augment(x: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """Train-time only: contrast / brightness jitter and a random shift of up to 2 px."""
    n = x.shape[0]
    # random numbers come from the CPU generator, then move to x's device: works on CUDA too and
    # the same seed gives the same numbers on CPU and GPU
    scale = 1 + (torch.rand(n, 1, 1, 1, generator=gen) - 0.5).to(x.device) * 0.4
    shift = (torch.rand(n, 1, 1, 1, generator=gen) - 0.5).to(x.device) * 0.4
    x = x * scale + shift
    dx, dy = (int(v) for v in torch.randint(-2, 3, (2,), generator=gen))
    return torch.roll(x, shifts=(dy, dx), dims=(2, 3))


@torch.no_grad()
def predict(model: nn.Module, x: np.ndarray, device: torch.device, batch: int = 2048) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(x), batch):
        out.append(torch.sigmoid(model(torch.from_numpy(x[i : i + batch]).to(device))).cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0, np.float32)


# ------------------------------------------------------------------ training
def train(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_va: np.ndarray,
    y_va: np.ndarray,
    *,
    epochs: int = 15,
    batch: int = 256,
    lr: float = 2e-3,
    width: int = 16,
    seed: int = 0,
    patience: int = 4,
    device: torch.device | None = None,
    log=print,
) -> tuple[nn.Module, dict]:
    """Train with weighted BCE; keep the epoch with the best fold-2 PR-AUC (early stopping)."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    np.random.seed(seed)
    gen = torch.Generator(device="cpu").manual_seed(seed)

    model = TinyBlinkCNN(width).to(device)
    n_pos = max(1, int(y_tr.sum()))
    pos_weight = torch.tensor((len(y_tr) - n_pos) / n_pos, device=device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))

    xt = torch.from_numpy(x_tr)
    yt = torch.from_numpy(y_tr.astype(np.float32))
    best = {"pr_auc": -1.0, "epoch": -1, "state": None}
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(xt), generator=gen)
        total = 0.0
        for i in range(0, len(order), batch):
            idx = order[i : i + batch]
            xb = augment(xt[idx].to(device), gen)
            yb = yt[idx].to(device)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            total += float(loss.detach()) * len(idx)
        sched.step()
        score = predict(model, x_va, device)
        ap = m.average_precision(y_va, score)
        history.append({"epoch": epoch, "train_loss": total / len(order), "val_pr_auc": ap})
        log(f"  epoch {epoch:2d}  loss {total / len(order):.4f}  val PR-AUC {ap:.3f}")
        if ap > best["pr_auc"]:
            best = {"pr_auc": ap, "epoch": epoch, "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
        elif epoch - best["epoch"] >= patience:
            log(f"  early stop: no gain for {patience} epochs")
            break
    model.load_state_dict(best["state"])
    return model, {"best_epoch": best["epoch"], "history": history, "pos_weight": float(pos_weight), "device": str(device)}


def evaluate(y: np.ndarray, score: np.ndarray, subject: np.ndarray, threshold: float) -> dict:
    pred = (score >= threshold).astype(int)
    out = dict(m.frame_metrics(y, pred))
    out["pr_auc"] = m.average_precision(y, score)
    out["threshold"] = float(threshold)
    out["per_subject_f1"] = {sid: m.frame_metrics(y[subject == sid], pred[subject == sid])["f1"] for sid in sorted(set(subject.tolist()))}
    return out


# ------------------------------------------------------------------ main
def _data_version(data_dir: Path, size) -> str:
    sha = hashlib.sha256((data_dir / "rt_bene_subjects.csv").read_bytes()).hexdigest()[:12]
    return f"RT-BENE (Zenodo 3685316) noglasses_eyes {size[0]}x{size[1]} gray, official folds, label 0.5 dropped, rt_bene_subjects.csv sha256 {sha}"


def main(argv: Sequence[str] | None = None) -> dict:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--data", type=Path, default=rt_bene.DEFAULT_DATA)
    p.add_argument("--run-id", default="blink-cnn-001")
    p.add_argument("--runs-dir", type=Path, default=None)
    p.add_argument("--size", type=int, nargs=2, default=[60, 36], metavar=("W", "H"))
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--width", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-subjects-per-fold", type=int, default=None)
    a = p.parse_args(argv)
    size = tuple(a.size)

    run = RunLogger(a.run_id, runs_dir=a.runs_dir, data_version=_data_version(a.data, size))
    if run.path.exists():
        raise FileExistsError(f"{run.path} already exists - choose a new --run-id")

    t0 = time.time()
    tr = rt_bene.load_patches(a.data, TRAIN_FOLDS, size=size, max_subjects_per_fold=a.max_subjects_per_fold)
    va = rt_bene.load_patches(a.data, VAL_FOLDS, size=size, max_subjects_per_fold=a.max_subjects_per_fold)
    print(f"train {tr.n} frames ({100 * tr.y.mean():.2f} % blink), val {va.n} ({100 * va.y.mean():.2f} %), {time.time() - t0:.0f} s")
    x_tr, x_va = to_input(tr.left, tr.right), to_input(va.left, va.right)
    y_tr, y_va = tr.y.astype(int), va.y.astype(int)

    t1 = time.time()
    model, info = train(x_tr, y_tr, x_va, y_va, epochs=a.epochs, batch=a.batch, lr=a.lr, width=a.width, seed=a.seed)
    train_s = time.time() - t1
    device = torch.device(info["device"])
    score = predict(model, x_va, device)
    thr, _ = m.best_f1_threshold(y_va, score)
    res = evaluate(y_va, score, va.subject, thr)

    print(f"\nfold 2 (validation), best epoch {info['best_epoch']}, threshold {thr:.3f}:")
    print(f"  F1 {res['f1']:.3f}  precision {res['precision']:.3f}  recall {res['recall']:.3f}  PR-AUC {res['pr_auc']:.3f}")
    print("  per subject F1: " + ", ".join(f"{s} {f:.3f}" for s, f in res["per_subject_f1"].items()))
    print("  compare: pixel_lr blink-001 F1 0.369 / PR-AUC 0.283 (30x18, same folds)")

    ckpt_dir = REPO_ROOT / "ml" / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt = ckpt_dir / f"{a.run_id}.pt"
    torch.save({"state_dict": model.state_dict(), "width": a.width, "size": size, "threshold": thr}, ckpt)

    run.config.update({
        "script": "ml/blink/train_cnn.py", "model": "TinyBlinkCNN", "params": count_params(model),
        "input": f"{size[0]}x{size[1]} gray, 2 channels (left, right), per-patch z-score",
        "epochs_max": a.epochs, "best_epoch": info["best_epoch"], "batch": a.batch, "lr": a.lr, "width": a.width,
        "seed": a.seed, "loss": f"BCE pos_weight {info['pos_weight']:.1f}", "augment": "contrast/brightness +-20 %, shift <= 2 px",
        "device": info["device"], "train_seconds": round(train_s), "train_folds": list(TRAIN_FOLDS), "val_folds": list(VAL_FOLDS),
        "max_subjects_per_fold": a.max_subjects_per_fold, "checkpoint": str(ckpt.relative_to(REPO_ROOT)),
    })
    run.log_metrics("val", {k: v for k, v in res.items() if k != "per_subject_f1"})
    run.log_metrics("val_per_subject_f1", res["per_subject_f1"])
    run.log_metrics("history", {f"epoch{h['epoch']}": round(h["val_pr_auc"], 4) for h in info["history"]})
    note = "frame level; best epoch and threshold chosen on fold 2 (optimistic); fold 3 not read"
    if a.max_subjects_per_fold:
        note = f"SMOKE RUN ({a.max_subjects_per_fold} subject(s) per fold) - " + note
    run.add_note(note)
    print(f"\nsaved {run.save()} and {ckpt}")
    print("row for PROJECT.md -> Experiment log:")
    print(run.to_markdown_row(keys=["val.f1", "val.pr_auc"], config_keys=["model", "params", "input", "best_epoch", "device"]))
    return res


if __name__ == "__main__":
    main()
