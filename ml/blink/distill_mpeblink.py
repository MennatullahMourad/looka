"""T2: teacher ensemble + knowledge distillation into the phone's TinyBlinkCNN (MPEblink, runs on Colab).

Why: the phone model (mpb-cnn-k5-001, TinyBlinkCNN width 16, k=5, ~25k params) has to stay tiny. Bigger
models fit MPEblink better but are too slow for the phone. Distillation trains the same tiny model to copy
the bigger models' soft scores. That carries some of their skill at no cost on the phone: same size, same
.tflite export (ml/blink/export_tflite.py).

Stages (each is one call; the teacher scores are cached, so the student runs can be repeated cheaply):
  teachers  train the 3 teachers on MPEblink train, pick the best epoch on val, save the logits on the train
            and val rows -> <out>/t2_teachers_<run-id>.npz
            * wide     TinyBlinkCNN width 64, k=5
            * resnet   SmallResNet width 32, k=5
            * longctx  TinyBlinkCNN width 32, k=9 (longer context, ~0.37 s at 24 fps)
  student   TinyBlinkCNN width 16, k=5, loss = (1-alpha) * weighted BCE(label)
            + alpha * T^2 * BCE(student/T, ensemble/T). The ensemble = mean of the teachers' debiased logits.
            --alpha 0 is the control: the same student and seed without the teachers.
            --student-k 9 (t2 finding: the k=9 teacher beat both bigger k=5 ones) tries a 9-frame student;
            the phone's CnnBlinkDetector already takes k as a parameter. A gain counts only if KD
            beats the control on the same seeds; report the mean over seeds (--seeds 0 1 2).

Protocol: the same as train_mpeblink.py.
  * MPEblink official train / val; test is never read.
  * Best epoch and threshold are chosen on val, so the val numbers are optimistic.
  * Actor overlap between train and val is not verified: state it next to every number.
  * Teachers are scored on their own training rows. That is standard KD, and their train scores are
    over-confident; the temperature T softens them.

Usage on Colab (after copying the code; see train_mpeblink.py):
  main(["teachers", "--frames", F, "--run-id", "t2-001"])
  main(["student", "--frames", F, "--teachers", ".../t2_teachers_t2-001.npz", "--alpha", "0", "--seeds", "0", "1", "2", "--run-id", "t2-s-a0"])
  main(["student", "--frames", F, "--teachers", ".../t2_teachers_t2-001.npz", "--alpha", "0.7", "--seeds", "0", "1", "2", "--run-id", "t2-s-a07"])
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
from torch.nn import functional as F
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

from ml.blink import mpeblink_data as md
from ml.blink.train_cnn import TinyBlinkCNN, augment, count_params
from ml.blink.train_mpeblink import batch_input, predict_logits
from ml.common import metrics as m
from ml.common.runlog import RunLogger

TEACHERS: dict[str, dict] = {
    "wide": {"arch": "tiny", "width": 64, "k": 5},
    "resnet": {"arch": "resnet", "width": 32, "k": 5},
    "longctx": {"arch": "tiny", "width": 32, "k": 9},
}
STUDENT = {"arch": "tiny", "width": 16, "k": 5}  # = the phone model (mpb-cnn-k5-001)


class SmallResNet(nn.Module):
    """3 residual stages (w, 2w, 4w) on 36x60 patches -> one logit. Teacher only (too slow for the phone)."""

    def __init__(self, width: int = 32, in_ch: int = 10):
        super().__init__()

        def stage(cin: int, cout: int) -> nn.Module:
            return _Res(cin, cout)

        self.stem = nn.Sequential(nn.Conv2d(in_ch, width, 3, padding=1, bias=False), nn.BatchNorm2d(width), nn.ReLU(inplace=True))
        self.body = nn.Sequential(stage(width, width), nn.MaxPool2d(2), stage(width, 2 * width), nn.MaxPool2d(2), stage(2 * width, 4 * width))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.2), nn.Linear(4 * width, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.body(self.stem(x))).squeeze(1)


class _Res(nn.Module):
    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.a = nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                               nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout))
        self.skip = nn.Identity() if cin == cout else nn.Conv2d(cin, cout, 1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(self.a(x) + self.skip(x))


def make_model(spec: dict) -> nn.Module:
    in_ch = 2 * spec["k"]
    if spec["arch"] == "tiny":
        return TinyBlinkCNN(spec["width"], in_ch=in_ch)
    if spec["arch"] == "resnet":
        return SmallResNet(spec["width"], in_ch=in_ch)
    raise ValueError(spec["arch"])


def kd_loss(logit: torch.Tensor, y: torch.Tensor, teacher_logit: torch.Tensor | None, *, pos_weight: float,
            alpha: float, temp: float) -> torch.Tensor:
    """(1-alpha) * weighted BCE(y) + alpha * T^2 * BCE(sigmoid(logit/T), sigmoid(teacher/T)).

    The teacher logits are debiased (the pos_weight push is taken out, as in the saved scores), so the soft
    target is a calibrated-ish probability. The student's own logit carries the pos_weight bias in the hard
    part only; the soft part compares the student's debiased logit with the teacher's."""
    pw = torch.tensor(pos_weight, device=logit.device)
    hard = F.binary_cross_entropy_with_logits(logit, y, pos_weight=pw)
    if teacher_logit is None or alpha == 0:
        return hard
    off = math.log(pos_weight)
    soft_t = torch.sigmoid(teacher_logit / temp)
    soft = F.binary_cross_entropy_with_logits((logit - off) / temp, soft_t) * temp**2
    return (1 - alpha) * hard + alpha * soft


def fit(tr: dict, va: dict, spec: dict, *, epochs: int, batch: int, lr: float, seed: int, patience: int, device,
        teacher_train: np.ndarray | None = None, alpha: float = 0.0, temp: float = 2.0, log=print) -> tuple[nn.Module, dict]:
    """Train `spec` on train rows (EMA, OneCycle; the same loop as train_mpeblink.train) with optional KD."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    k = spec["k"]
    nbr_tr, nbr_va = md.neighbor_index(tr, k), md.neighbor_index(va, k)
    y_tr = tr["blink"].astype(np.float32)
    n_pos = max(1, int(y_tr.sum()))
    pos_weight = (len(y_tr) - n_pos) / n_pos
    model = make_model(spec).to(device)
    ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(0.999), use_buffers=True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    steps = epochs * math.ceil(len(y_tr) / batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=max(1, steps))
    yt = torch.from_numpy(y_tr)
    tt = torch.from_numpy(teacher_train.astype(np.float32)) if teacher_train is not None else None
    y_va = va["blink"].astype(int)
    best = {"pr_auc": -1.0, "epoch": 0, "state": None}
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(y_tr), generator=gen).numpy()
        total, t0 = 0.0, time.time()
        for i in range(0, len(order), batch):
            idx = order[i : i + batch]
            xb = augment(batch_input(tr["patches"], nbr_tr, idx, device), gen)
            loss = kd_loss(model(xb), yt[idx].to(device), tt[idx].to(device) if tt is not None else None,
                           pos_weight=pos_weight, alpha=alpha, temp=temp)
            opt.zero_grad(set_to_none=True)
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
    final = make_model(spec).to(device)
    final.load_state_dict(best["state"])
    return final, {"best_epoch": best["epoch"], "history": history, "pos_weight": pos_weight, "params": count_params(final)}


def val_result(y: np.ndarray, logits_debiased: np.ndarray) -> dict:
    score = 1.0 / (1.0 + np.exp(-logits_debiased))
    thr, _ = m.best_f1_threshold(y, score)
    res = dict(m.frame_metrics(y, (score >= thr).astype(int)))
    res["pr_auc"] = m.average_precision(y, score)
    res["threshold"] = thr
    return res


def _load(frames: Path, max_clips: int | None):
    tr = md.load_split(frames, "train", max_clips=max_clips)
    va = md.load_split(frames, "val", max_clips=max_clips)
    return tr, va


def run_teachers(a, device) -> dict:
    tr, va = _load(a.frames, a.max_clips)
    out: dict[str, np.ndarray] = {"train_n": np.array([len(tr["blink"])]), "val_n": np.array([len(va["blink"])])}
    results = {}
    a.out_dir.mkdir(parents=True, exist_ok=True)
    for name in a.only or list(TEACHERS):
        spec = TEACHERS[name]
        part = a.out_dir / f"t2_teacher_{a.run_id}_{name}.npz"  # one file per finished teacher (resume after a disconnect)
        if part.exists():
            with np.load(part, allow_pickle=False) as z:
                if len(z["train"]) == len(tr["blink"]) and len(z["val"]) == len(va["blink"]):
                    out[f"{name}_train"], out[f"{name}_val"] = z["train"], z["val"]
                    results[name] = {**val_result(va["blink"].astype(int), out[f"{name}_val"]), "params": int(z["params"][0]), "best_epoch": int(z["best_epoch"][0])}
                    print(f"\nteacher {name}: already done ({part.name}), val PR-AUC {results[name]['pr_auc']:.3f} - skipped")
                    continue
        print(f"\nteacher {name}: {spec}")
        model, info = fit(tr, va, spec, epochs=a.epochs, batch=a.batch, lr=a.lr, seed=a.seed, patience=a.patience, device=device)
        off = math.log(info["pos_weight"])
        for split, rows in (("train", tr), ("val", va)):
            out[f"{name}_{split}"] = predict_logits(model, rows["patches"], md.neighbor_index(rows, spec["k"]), device) - off
        results[name] = {**val_result(va["blink"].astype(int), out[f"{name}_val"]), "params": info["params"], "best_epoch": info["best_epoch"]}
        np.savez_compressed(part, train=out[f"{name}_train"], val=out[f"{name}_val"], params=np.array([info["params"]]), best_epoch=np.array([info["best_epoch"]]))
        if spec["arch"] == "tiny":  # exportable with export_tflite.py (same TinyBlinkCNN as the phone)
            torch.save({"state_dict": model.state_dict(), "width": spec["width"], "in_ch": 2 * spec["k"], "temporal": spec["k"],
                        "size": (60, 36), "logit_offset": off}, a.out_dir / f"t2_teacher_{a.run_id}_{name}.pt")
        print(f"  {name}: val PR-AUC {results[name]['pr_auc']:.3f}  F1 {results[name]['f1']:.3f}  params {info['params']:,}  (saved {part.name})")
    names = [n for n in (a.only or list(TEACHERS))]
    out["ensemble_train"] = np.mean([out[f"{n}_train"] for n in names], axis=0)
    out["ensemble_val"] = np.mean([out[f"{n}_val"] for n in names], axis=0)
    out["names"] = np.array(names)
    results["ensemble"] = val_result(va["blink"].astype(int), out["ensemble_val"])
    print(f"\nensemble of {names}: val PR-AUC {results['ensemble']['pr_auc']:.3f}  F1 {results['ensemble']['f1']:.3f}")
    path = a.out_dir / f"t2_teachers_{a.run_id}.npz"
    np.savez_compressed(path, **out)
    print(f"saved {path}")
    return results


def run_student(a, device) -> dict:
    tr, va = _load(a.frames, a.max_clips)
    with np.load(a.teachers, allow_pickle=False) as z:
        if int(z["train_n"][0]) != len(tr["blink"]) or int(z["val_n"][0]) != len(va["blink"]):
            raise ValueError("teacher file rows do not match these splits (other --max-clips or data?)")
        teach = z["ensemble_train"]
    y_va = va["blink"].astype(int)
    spec = {"arch": "tiny", "width": a.student_width, "k": a.student_k}
    per_seed = []
    import json

    for seed in a.seeds:
        done = a.out_dir / f"{a.run_id}-seed{seed}.json"  # one file per finished seed (resume after a disconnect)
        if done.exists():
            per_seed.append(json.loads(done.read_text()))
            print(f"\nstudent seed {seed}: already done ({done.name}), val PR-AUC {per_seed[-1]['pr_auc']:.3f} - skipped")
            continue
        print(f"\nstudent {spec} alpha={a.alpha} T={a.temp} seed={seed}")
        model, info = fit(tr, va, spec, epochs=a.epochs, batch=a.batch, lr=a.lr, seed=seed, patience=a.patience,
                          device=device, teacher_train=teach, alpha=a.alpha, temp=a.temp)
        off = math.log(info["pos_weight"])
        logits = predict_logits(model, va["patches"], md.neighbor_index(va, spec["k"]), device) - off
        res = val_result(y_va, logits)
        res.update(seed=seed, best_epoch=info["best_epoch"], params=info["params"])
        per_seed.append(res)
        print(f"  seed {seed}: val PR-AUC {res['pr_auc']:.3f}  F1 {res['f1']:.3f}")
        a.out_dir.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": model.state_dict(), "width": spec["width"], "in_ch": 2 * spec["k"], "temporal": spec["k"],
                    "size": (60, 36), "threshold": res["threshold"], "logit_offset": off, "kd_alpha": a.alpha, "kd_temp": a.temp},
                   a.out_dir / f"{a.run_id}-seed{seed}.pt")
        # val scores in the train_mpeblink format, for compare_mpeblink.py and calibrate.py (T3)
        np.savez_compressed(a.out_dir / f"cnn_scores_{a.run_id}-seed{seed}.npz", **{k: v for k, v in va.items() if k != "patches"},
                            cnn_score=(1.0 / (1.0 + np.exp(-logits))).astype(np.float32), rtbene_threshold=np.array([float("nan")]))
        done.write_text(json.dumps({k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in res.items()}))
    pr = [r["pr_auc"] for r in per_seed]
    f1 = [r["f1"] for r in per_seed]
    summary = {"pr_auc_mean": float(np.mean(pr)), "pr_auc_sd": float(np.std(pr)), "f1_mean": float(np.mean(f1)), "per_seed": per_seed}
    print(f"\nalpha={a.alpha}: PR-AUC {summary['pr_auc_mean']:.3f} ± {summary['pr_auc_sd']:.3f}, F1 {summary['f1_mean']:.3f} over seeds {a.seeds}")
    print("  compare: the control (--alpha 0) on the same seeds; phone model mpb-cnn-k5-001 val PR-AUC 0.469; MediaPipe 0.091")
    return summary


def main(argv: Sequence[str] | None = None) -> dict:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("stage", choices=["teachers", "student"])
    p.add_argument("--frames", type=Path, required=True)
    p.add_argument("--run-id", required=True)
    p.add_argument("--teachers", type=Path, help="student: the t2_teachers_*.npz file")
    p.add_argument("--only", nargs="*", choices=list(TEACHERS), help="teachers: train only these")
    p.add_argument("--alpha", type=float, default=0.7)
    p.add_argument("--temp", type=float, default=2.0)
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--student-width", type=int, default=STUDENT["width"], help="student: TinyBlinkCNN width (16 = phone model)")
    p.add_argument("--student-k", type=int, default=STUDENT["k"], help="student: frames per input (5 = phone model; 9 = like longctx)")
    p.add_argument("--seed", type=int, default=0, help="teachers: seed")
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--patience", type=int, default=4)
    p.add_argument("--max-clips", type=int, default=None)
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--runs-dir", type=Path, default=None)
    p.add_argument("--commit", default=None)
    p.add_argument("--resume", action="store_true", help="continue a stopped run: keep the finished teachers / seeds")
    a = p.parse_args(argv)
    a.out_dir = a.out_dir or a.frames.parent
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run = RunLogger(a.run_id, runs_dir=a.runs_dir, commit=a.commit, data_version="MPEblink (Zenodo 7754768) status-0 rows, train / val official splits, 60x36 gray")
    if run.path.exists() and not a.resume:
        raise FileExistsError(f"{run.path} already exists - choose a new --run-id (or --resume)")
    t0 = time.time()
    if a.stage == "teachers":
        res = run_teachers(a, device)
        run.config.update({"script": "ml/blink/distill_mpeblink.py teachers", "teachers": {n: TEACHERS[n] for n in (a.only or TEACHERS)},
                           "epochs_max": a.epochs, "seed": a.seed, "device": str(device), "seconds": round(time.time() - t0), "max_clips": a.max_clips})
        for name, r in res.items():
            run.log_metrics(f"val_{name}", {k: v for k, v in r.items() if isinstance(v, (int, float))})
    else:
        if a.teachers is None:
            raise SystemExit("student needs --teachers")
        res = run_student(a, device)
        run.config.update({"script": "ml/blink/distill_mpeblink.py student", "student": {"arch": "tiny", "width": a.student_width, "k": a.student_k}, "alpha": a.alpha, "temp": a.temp,
                           "seeds": a.seeds, "teachers_file": a.teachers.name, "epochs_max": a.epochs, "device": str(device),
                           "seconds": round(time.time() - t0), "max_clips": a.max_clips})
        run.log_metrics("val", {"pr_auc_mean": res["pr_auc_mean"], "pr_auc_sd": res["pr_auc_sd"], "f1_mean": res["f1_mean"]})
    note = "MPEblink val; best epoch and threshold chosen on val (optimistic); test not read; actor overlap train/val not verified"
    if a.max_clips:
        note = f"SMOKE RUN ({a.max_clips} clips per split) - " + note
    run.add_note(note)
    print(f"\nsaved {run.save(overwrite=a.resume)}")
    return res


if __name__ == "__main__":
    main()
