"""Quality guard model: big glasses reflection / unclear eye on MRL Eye (IDEA.md "Model 2 - Quality guard").

Target: reflections == 2 ("big") -> unreliable, reason "reflection". Split by subject (mrl_data). Compared on the
SAME val images with two baselines, and the model must beat the rule (IDEA.md):
  * rule_bright   : share of near-white pixels (>= 240) in the eye patch, threshold chosen on val - what a
                    hand-written rule would do with glare;
  * pixel_lr      : logistic regression on 30 x 18 pixels (ml/blink/baseline_pixels.fit_logreg);
  * cnn           : TinyBlinkCNN (in_ch 1, width 16) with weighted BCE, EMA, augmentation (as the blink model).
PR-AUC (main), F1 at the best-F1 threshold on val (optimistic), recall at 90 % precision, and per-subject
numbers. Error analysis by glasses / lighting / sensor. Test subjects only with --final (once).
MRL is near-infrared lab imagery (RealSense / IDS / Aptina): results say nothing yet about a phone's RGB
camera - state this next to every number.
Usage (Colab): ml/notebooks/train_reflection_colab.py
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

from ml.blink.baseline_pixels import fit_logreg, predict_score
from ml.blink.train_cnn import TinyBlinkCNN, augment, count_params
from ml.common import metrics as m
from ml.common.runlog import RunLogger
from ml.quality import mrl_data as mr


def bright_share(x: np.ndarray, level: int = 240) -> np.ndarray:
    return (x >= level).reshape(len(x), -1).mean(axis=1)


def pixels(x: np.ndarray) -> np.ndarray:
    small = x.reshape(len(x), 18, 2, 30, 2).mean(axis=(2, 4))  # 60x36 -> 30x18
    f = small.reshape(len(x), -1).astype(np.float64) / 255.0
    return f - f.mean(axis=1, keepdims=True)


def to_tensor(x: np.ndarray, device) -> torch.Tensor:
    t = torch.from_numpy(x).to(device).float()[:, None]
    mu = t.mean(dim=(2, 3), keepdim=True)
    sd = t.std(dim=(2, 3), keepdim=True, unbiased=False).clamp_min(1e-3)
    return (t - mu) / sd


@torch.no_grad()
def predict(model: nn.Module, x: np.ndarray, device, batch: int = 4096) -> np.ndarray:
    model.eval()
    return np.concatenate([model(to_tensor(x[i:i + batch], device)).float().cpu().numpy() for i in range(0, len(x), batch)])


def train_cnn(tr, va, *, epochs, batch, lr, seed, patience, device, log=print):
    torch.manual_seed(seed)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    y = tr["y"].astype(np.float32)
    pos = max(1.0, float(y.sum()))
    pos_weight = (len(y) - pos) / pos
    model = TinyBlinkCNN(16, in_ch=1).to(device)
    ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(0.999), use_buffers=True)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight, device=device))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    steps = epochs * math.ceil(len(y) / batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=max(1, steps))
    yt = torch.from_numpy(y)
    best = {"ap": -1.0, "epoch": 0, "state": None}
    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(y), generator=gen).numpy()
        t0, total = time.time(), 0.0
        for i in range(0, len(order), batch):
            idx = order[i:i + batch]
            xb = augment(to_tensor(tr["x"][idx], device), gen)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(xb), yt[idx].to(device))
            loss.backward()
            opt.step()
            sched.step()
            ema.update_parameters(model)
            total += float(loss.detach()) * len(idx)
        ap = m.average_precision(va["y"], predict(ema.module, va["x"], device))
        log(f"  epoch {epoch:2d} loss {total / len(order):.4f} val PR-AUC (EMA) {ap:.3f} {time.time() - t0:.0f} s")
        if ap > best["ap"]:
            best = {"ap": ap, "epoch": epoch, "state": {k: v.detach().cpu().clone() for k, v in ema.module.state_dict().items()}}
        elif epoch - best["epoch"] >= patience:
            log("  early stop")
            break
    final = TinyBlinkCNN(16, in_ch=1).to(device)
    final.load_state_dict(best["state"])
    return final, {"best_epoch": best["epoch"], "pos_weight": pos_weight}


def judge(y: np.ndarray, s: np.ndarray, subject: np.ndarray, thr: float | None = None) -> dict:
    if thr is None:
        thr, _ = m.best_f1_threshold(y, s)
    out = {"pr_auc": m.average_precision(y, s), "threshold": float(thr), **m.frame_metrics(y, (s >= thr).astype(int))}
    # recall at >= 90 % precision (how much glare we catch without flagging many good frames)
    order = np.argsort(-s)
    tp = np.cumsum(y[order])
    prec = tp / np.arange(1, len(y) + 1)
    ok = np.flatnonzero(prec >= 0.9)
    out["recall_at_p90"] = float(tp[ok.max()] / max(1, y.sum())) if len(ok) else 0.0
    out["per_subject_pr_auc"] = {str(u): (m.average_precision(y[subject == u], s[subject == u]) if y[subject == u].any() else None)
                                 for u in np.unique(subject)}
    return out


def by_group(d: dict, s: np.ndarray, thr: float) -> dict:
    pred = s >= thr
    res = {}
    for g in ("glasses", "lighting", "sensor"):
        for v in np.unique(d[g]):
            k = d[g] == v
            yk = d["y"][k]
            res[f"{g}={int(v)}"] = {"n": int(k.sum()), "positives": int(yk.sum()),
                                    "recall": float(pred[k][yk == 1].mean()) if yk.any() else None,
                                    "false_alarm_rate": float(pred[k][yk == 0].mean()) if (yk == 0).any() else None}
    return res


def main(argv: Sequence[str] | None = None) -> dict:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--cache", type=Path, required=True, help="npz from mrl_data.cache (train + val)")
    p.add_argument("--run-id", required=True)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--patience", type=int, default=4)
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--runs-dir", type=Path, default=None)
    p.add_argument("--commit", default=None)
    a = p.parse_args(argv)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log = RunLogger(a.run_id, runs_dir=a.runs_dir, commit=a.commit,
                    data_version=f"MRL Eye (Kaggle mirror) subject split {mr.SPLIT_FILE.name} (26/6/5 subjects), 60x36 gray; train + val")
    if log.path.exists():
        raise FileExistsError(f"{log.path} already exists - choose a new --run-id")
    tr, va = mr.from_cache(a.cache, "train"), mr.from_cache(a.cache, "val")
    if set(np.unique(tr["subject"])) & set(np.unique(va["subject"])):
        raise ValueError("a subject is in train and val")
    print(f"train {len(tr['y']):,} ({100 * tr['y'].mean():.1f} % big reflection, {len(np.unique(tr['subject']))} subjects), "
          f"val {len(va['y']):,} ({100 * va['y'].mean():.1f} %, {len(np.unique(va['subject']))} subjects), device {device}")

    scores = {"rule_bright": bright_share(va["x"])}
    w, b = fit_logreg(pixels(tr["x"]), tr["y"].astype(int), l2=1e-3)
    scores["pixel_lr"] = predict_score(pixels(va["x"]), w, b)
    model, info = train_cnn(tr, va, epochs=a.epochs, batch=a.batch, lr=a.lr, seed=a.seed, patience=a.patience, device=device)
    scores["cnn"] = predict(model, va["x"], device)

    res: dict[str, object] = {"cnn_params": count_params(model), **info}
    for name, s in scores.items():
        res[name] = judge(va["y"], s, va["subject"])
    res["cnn_groups"] = by_group(va, scores["cnn"], res["cnn"]["threshold"])  # type: ignore[index]
    res["rule_groups"] = by_group(va, scores["rule_bright"], res["rule_bright"]["threshold"])  # type: ignore[index]
    lo, hi, n = _boot(va["y"], scores["cnn"], scores["rule_bright"], va["subject"])
    res["diff_cnn_minus_rule"] = {"pr_auc": res["cnn"]["pr_auc"] - res["rule_bright"]["pr_auc"], "ci95": [lo, hi], "n": n}  # type: ignore[index]

    print("\n| method | PR-AUC | F1 | precision | recall | recall @ P90 |\n|---|---|---|---|---|---|")
    for name in scores:
        r = res[name]
        print(f"| {name} | {r['pr_auc']:.3f} | {r['f1']:.3f} | {r['precision']:.3f} | {r['recall']:.3f} | {r['recall_at_p90']:.3f} |")  # type: ignore[index]
    d = res["diff_cnn_minus_rule"]
    print(f"PR-AUC cnn - rule {d['pr_auc']:+.3f} (95 % CI over val subjects {lo:+.3f} .. {hi:+.3f}, n={n}; only 6 subjects)")  # type: ignore[index]
    print("cnn by group (val, best-F1 threshold):")
    for k, v in res["cnn_groups"].items():  # type: ignore[union-attr]
        print(f"  {k}: n={v['n']}, big reflections {v['positives']}, recall {v['recall']}, false alarm rate {v['false_alarm_rate']}")

    out_dir = a.out_dir or a.cache.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "width": 16, "in_ch": 1, "size": (60, 36),
                "threshold": res["cnn"]["threshold"], "target": "MRL reflections == 2"}, out_dir / f"{a.run_id}.pt")  # type: ignore[index]
    log.config.update({"script": "ml/quality/train_reflection.py", "epochs_max": a.epochs, "best_epoch": info["best_epoch"],
                       "batch": a.batch, "lr": a.lr, "seed": a.seed, "params": res["cnn_params"], "device": str(device)})
    log.log_metrics("val", {f"{n}_{k}": res[n][k] for n in scores for k in ("pr_auc", "f1", "recall_at_p90")})  # type: ignore[index]
    log.log_metrics("val", {"diff_ci95": [lo, hi]})
    log.add_note("MRL val (6 subjects) - thresholds on val (optimistic); test subjects not read; near-infrared lab images, "
                 "NOT a phone RGB camera; target = MRL 'big reflection' label")
    print(f"\nsaved {log.save()} and {out_dir / (a.run_id + '.pt')}")
    print(log.to_markdown_row(keys=["val.cnn_pr_auc", "val.rule_bright_pr_auc", "val.pixel_lr_pr_auc", "val.cnn_recall_at_p90"]))
    return res


def _boot(y, a, b, subject, n=500, seed=0):
    rng = np.random.default_rng(seed)
    u = np.unique(subject)
    rows = [np.flatnonzero(subject == s) for s in u]
    diffs = []
    for _ in range(n):
        idx = np.concatenate([rows[i] for i in rng.integers(0, len(u), len(u))])
        if y[idx].sum() == 0 or y[idx].sum() == len(idx):
            continue
        diffs.append(m.average_precision(y[idx], a[idx]) - m.average_precision(y[idx], b[idx]))
    return float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5)), len(diffs)


if __name__ == "__main__":
    main()
