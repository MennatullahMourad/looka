"""Teacher 2 for Blink v2: ImageNet-pretrained ResNet18 on each eye crop + a small temporal head (9-frame receptive field).

Data: rows dicts with clip / person / frame / blink / left60 / right60 (gray 36x60), sorted by (clip, person, frame):
  * RT-BENE folds 0+1 = train, fold 2 = validation (fold 3 is never read: rt_bene.load_patches refuses it),
  * MPEblink train / val from blink_features (`--mpeblink ml/data/processed/mpeblink`; test is refused by load_processed).
Training runs on chunks of up to CHUNK consecutive frames of one run (the backbone sees each frame once per chunk);
the head is 4 temporal convs (k=3) -> each output sees 9 frames centred on it. Imbalance: BCE with pos_weight = neg/pos.
Selection: --select last (default) keeps the weights after the final epoch (no choice on validation);
--select best keeps the epoch with the best mean validation PR-AUC (optimistic; only to reproduce teacher2-001).
Threshold: picked on validation only, 2-fold by subject/clip (picked on one half, scored on the other, both ways), so no reported number uses a threshold picked on the same people.
The ImageNet weights are cached in ml/data/torch_cache (gitignored).

    python -m ml.blink.teacher2 --run-id teacher2-001 [--mpeblink ml/data/processed/mpeblink] [--epochs 8]
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from ml.common import metrics as m

ROOT = Path(__file__).resolve().parents[2]
CHUNK, STRIDE, UP = 32, 16, (72, 120)  # chunk length, chunk stride, input size of each eye for the backbone


def device():
    import torch

    d = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", d, torch.cuda.get_device_name(0) if d.type == "cuda" else "(CUDA not available: CPU fallback)", flush=True)
    return d


# ------------------------------------------------------------------ data
def run_bounds(rows) -> list[tuple[int, int]]:
    c, p, f = rows["clip"], rows["person"], rows["frame"]
    new = np.ones(len(f), bool)
    new[1:] = (c[1:] != c[:-1]) | (p[1:] != p[:-1]) | (f[1:] != f[:-1] + 1)
    s = np.flatnonzero(new)
    return list(zip(s.tolist(), np.r_[s[1:], len(f)].tolist()))


def chunks(rows, length: int = CHUNK, stride: int = STRIDE) -> np.ndarray:
    """(start, n) of training chunks inside runs; short runs give one shorter chunk."""
    out = []
    for a, b in run_bounds(rows):
        if b - a <= length:
            out.append((a, b - a))
        else:
            starts = list(range(a, b - length + 1, stride))
            if starts[-1] != b - length:
                starts.append(b - length)
            out += [(s, length) for s in starts]
    return np.array(out, np.int64).reshape(-1, 2)


def concat_rows(parts: list[dict]) -> dict:
    keys = ("clip", "person", "frame", "blink", "left60", "right60")
    return {k: np.concatenate([np.asarray(p[k]) if k != "clip" else np.asarray(p[k]).astype(str) for p in parts]) for k in keys}


def load_data(mpeblink: Path | None, max_subjects: int | None = None):
    from ml.blink import baselines_v2 as bv
    from ml.common import rt_bene

    kw = {"size": None, "max_subjects_per_fold": max_subjects}
    tr = bv.rtbene_rows(rt_bene.load_patches(folds=(0, 1), **kw))
    va = {"rtbene_fold2": bv.rtbene_rows(rt_bene.load_patches(folds=(2,), **kw))}
    for d in (tr, va["rtbene_fold2"]):
        d["clip"] = np.char.add("rtbene/", d["clip"].astype(str))
    parts = [tr]
    if mpeblink is not None:
        parts.append(bv.load_processed(mpeblink, "train"))
        va["mpeblink_val"] = bv.load_processed(mpeblink, "val")
    return concat_rows(parts), va


# ------------------------------------------------------------------ model
def build_model(pretrained: bool = True):
    import torch
    from torch import nn
    from torchvision.models import ResNet18_Weights, resnet18

    os.environ.setdefault("TORCH_HOME", str(ROOT / "ml" / "data" / "torch_cache"))

    class Teacher2(nn.Module):
        def __init__(self):
            super().__init__()
            net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
            self.backbone = nn.Sequential(*list(net.children())[:-1])  # -> (N, 512, 1, 1)
            self.proj = nn.Sequential(nn.Linear(1024, 128), nn.ReLU(inplace=True), nn.Dropout(0.2))
            layers = []
            for _ in range(4):  # receptive field 9 frames
                layers += [nn.Conv1d(128, 128, 3, padding=1, padding_mode="replicate"), nn.BatchNorm1d(128), nn.ReLU(inplace=True)]
            self.temporal = nn.Sequential(*layers)
            self.out = nn.Conv1d(128, 1, 1)
            self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
            self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        def forward(self, x):  # x: (B, L, 2, 36, 60) uint8 -> (B, L) logits
            B, L = x.shape[:2]
            z = x.reshape(B * L * 2, 1, *x.shape[3:]).float() / 255.0
            z = nn.functional.interpolate(z, size=UP, mode="bilinear", align_corners=False)
            z = (z.expand(-1, 3, -1, -1) - self.mean) / self.std
            f = self.backbone(z).flatten(1).view(B, L, 1024)
            h = self.temporal(self.proj(f).transpose(1, 2))
            return self.out(h).squeeze(1)

    return Teacher2()


def augment(x, gen):
    """x (B, L, 2, H, W) uint8 tensor: same random brightness / contrast / shift for a whole chunk."""
    import torch

    B = x.shape[0]
    xf = x.float()
    a = 1 + (torch.rand(B, 1, 1, 1, 1, generator=gen, device="cpu").to(x.device) - 0.5) * 0.5
    b = (torch.rand(B, 1, 1, 1, 1, generator=gen, device="cpu").to(x.device) - 0.5) * 40
    mu = xf.mean(dim=(1, 2, 3, 4), keepdim=True)
    xf = ((xf - mu) * a + mu + b).clamp(0, 255)
    dy, dx = (int(v) for v in torch.randint(-2, 3, (2,), generator=gen))
    return torch.roll(xf, shifts=(dy, dx), dims=(3, 4)).to(torch.uint8)


# ------------------------------------------------------------------ train / predict
def patches(rows) -> np.ndarray:
    return np.stack([rows["left60"], rows["right60"]], axis=1)  # (N, 2, 36, 60)


def predict(model, rows, dev, seg: int = 128, ctx: int = 4) -> np.ndarray:
    """Sigmoid score per row; each run is cut in segments with `ctx` frames of context on both sides."""
    import torch

    model.eval()
    P = patches(rows)
    out = np.zeros(len(P), np.float32)
    with torch.no_grad(), torch.autocast(dev.type, enabled=dev.type == "cuda"):
        for a, b in run_bounds(rows):
            for s in range(a, b, seg):
                e = min(s + seg, b)
                lo, hi = max(a, s - ctx), min(b, e + ctx)
                x = torch.from_numpy(P[lo:hi][None]).to(dev)
                logit = model(x)[0, s - lo:s - lo + (e - s)].float()
                out[s:e] = torch.sigmoid(logit).cpu().numpy()
    return out


def _log(*a):
    print(*a, flush=True)  # one line per epoch even when stdout is a pipe


def train(tr, vals: dict, *, epochs: int, lr: float, batch: int, seed: int, dev, select: str = "last", log=_log):
    import torch
    from torch import nn

    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    model = build_model().to(dev)
    P, y = patches(tr), tr["blink"].astype(np.float32)
    ch = chunks(tr)
    pos = max(1.0, float(y.sum()))
    pos_weight = torch.tensor((len(y) - pos) / pos, device=dev)
    log(f"train rows {len(y):,} (blink {100 * y.mean():.2f} %), chunks {len(ch):,}, pos_weight {pos_weight.item():.1f}")
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    steps = epochs * int(np.ceil(len(ch) / batch))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    scaler = torch.amp.GradScaler(enabled=dev.type == "cuda")
    best, best_state, history = -1.0, None, []
    for ep in range(epochs):
        model.train()
        t0, tot = time.time(), 0.0
        order = torch.randperm(len(ch), generator=gen).numpy()
        for i in range(0, len(order), batch):
            sel = ch[order[i:i + batch]]
            L = int(sel[:, 1].max())
            idx = np.minimum(sel[:, :1] + np.arange(L)[None], sel[:, :1] + sel[:, 1:] - 1)  # pad by repeating the last frame
            mask = torch.from_numpy(np.arange(L)[None] < sel[:, 1:]).to(dev)
            x = augment(torch.from_numpy(P[idx]).to(dev), gen)
            t = torch.from_numpy(y[idx]).to(dev)
            with torch.autocast(dev.type, enabled=dev.type == "cuda"):
                logit = model(x)
            loss = nn.functional.binary_cross_entropy_with_logits(logit.float(), t, pos_weight=pos_weight, reduction="none")
            loss = (loss * mask).sum() / mask.sum()
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item() * len(sel)
        aps = {k: m.average_precision(v["blink"].astype(int), predict(model, v, dev)) for k, v in vals.items()}
        score = float(np.mean(list(aps.values())))
        history.append({"epoch": ep + 1, "loss": tot / len(ch), **{f"pr_auc_{k}": a for k, a in aps.items()}, "sec": time.time() - t0})
        log(f"epoch {ep + 1}/{epochs} loss {tot / len(ch):.4f} " + " ".join(f"{k} PR-AUC {a:.3f}" for k, a in aps.items())
            + f" ({time.time() - t0:.0f} s)")
        if select == "best" and score > best:
            best, best_state = score, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if select == "best" and best_state is not None:
        model.load_state_dict(best_state)
    return model, history


# ------------------------------------------------------------------ report
def group_of(rows) -> np.ndarray:
    return np.asarray(rows["clip"]).astype(str)


def two_fold_eval(rows, score, seed: int = 0) -> dict:
    """Threshold on validation only: groups (subjects / clips) split in two halves; threshold picked (best F1) on one
    half and applied to the other, both ways; metrics on the union of the two held-out predictions."""
    from ml.blink import baselines_v2 as bv

    g = group_of(rows)
    ug = np.unique(g)
    rng = np.random.default_rng(seed)
    half = set(rng.permutation(ug)[: len(ug) // 2].tolist())
    in_a = np.array([x in half for x in g])
    y = rows["blink"].astype(int)
    pred_thr = np.zeros(len(y))
    thrs = []
    if len(ug) < 2:  # smoke runs only: one group cannot be split
        in_a = np.ones(len(g), bool)
    for pick, apply in ((in_a, ~in_a), (~in_a, in_a)):
        if not pick.any() or not apply.any():
            pick, apply = np.ones(len(g), bool), np.ones(len(g), bool)
        t, _ = m.best_f1_threshold(y[pick], score[pick])
        pred_thr[apply] = t
        thrs.append(float(t))
    # a per-row threshold: evaluate() takes one threshold, so shift the score instead (same decisions)
    res = bv.evaluate(rows, y, score - pred_thr, 0.0, min_sec=20.0 if not str(g[0]).startswith("rtbene") else None)
    res["pr_auc"] = m.average_precision(y, score)  # ranking metric on the raw score
    res["threshold"] = thrs
    res["threshold_all_val"] = float(m.best_f1_threshold(y, score)[0])
    return res


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run-id", default="teacher2-001")
    ap.add_argument("--mpeblink", type=Path, default=None, help="ml/data/processed/mpeblink (train + val); RT-BENE only if absent")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--batch", type=int, default=24, help="chunks per step (x32 frames x2 eyes)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--select", choices=("last", "best"), default="last",
                    help="last = weights after the final epoch; best = best val PR-AUC epoch (optimistic, reproduces teacher2-001)")
    ap.add_argument("--max-subjects", type=int, default=None, help="smoke runs only")
    ap.add_argument("--compare", action="append", default=[], help="name=ckpt of a TinyBlinkCNN, e.g. k9=ml/checkpoints/t2-s9-a07-seed1.pt")
    ap.add_argument("--commit", default="uncommitted")
    a = ap.parse_args(argv)
    import torch

    from ml.blink import baseline_pixels as bp
    from ml.blink import baselines_v2 as bv

    dev = device()
    tr, vals = load_data(a.mpeblink, a.max_subjects)
    model, history = train(tr, vals, epochs=a.epochs, lr=a.lr, batch=a.batch, seed=a.seed, dev=dev, select=a.select)
    ckpt = ROOT / "ml" / "checkpoints" / f"{a.run_id}.pt"
    ckpt.parent.mkdir(exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "arch": "resnet18-imagenet + 4x conv1d(k3)", "input": "gray 36x60 x2 eyes, up to 72x120",
                "select": a.select, "history": history}, ckpt)

    is_rt = np.char.startswith(group_of(tr), "rtbene/")
    rt_tr = {k: v[is_rt] for k, v in tr.items()}
    w = bp.fit_logreg(bp.patch_features(rt_tr["left60"], rt_tr["right60"]), rt_tr["blink"].astype(int), l2=0.01)
    others = {n: bv.cnn_scorer(Path(p), str(dev)) for n, p in (c.split("=", 1) for c in a.compare)}
    results: dict[str, dict] = {}
    sel_txt = "last epoch" if a.select == "last" else "best epoch on val (optimistic)"
    for vname, v in vals.items():
        scores = {"teacher2": predict(model, v, dev)}
        if vname == "rtbene_fold2":
            scores["pixel_lr"] = bp.predict_score(bp.patch_features(v["left60"], v["right60"]), *w)
        for n, fn in others.items():
            scores[n] = fn(v)
        results[vname] = {n: two_fold_eval(v, np.nan_to_num(s, nan=-1e9)) for n, s in scores.items()}
        print(f"\n### {a.run_id}: {vname} ({len(v['blink']):,} rows, blink {100 * v['blink'].mean():.2f} %), threshold 2-fold on val, "
              f"selection: {sel_txt}")
        print("| method | PR-AUC | bal. acc | frame F1 | event F1 (overlap) | rate MAE /min | thresholds (half A, half B) |\n|---|---|---|---|---|---|---|")
        for n, r in results[vname].items():
            rate = "-" if np.isnan(r["rate_mae"]) else f"{r['rate_mae']:.2f} ({r['tracks']} tracks)"
            print(f"| {n} | {r['pr_auc']:.3f} | {r['bal_acc']:.3f} | {r['frame_f1']:.3f} | {r['event_f1']:.3f} | {rate} | "
                  f"{r['threshold'][0]:.3f}, {r['threshold'][1]:.3f} |")
    out = {"run_id": a.run_id, "commit": a.commit, "device": str(dev), "epochs": a.epochs, "lr": a.lr, "batch": a.batch,
           "seed": a.seed, "select": a.select, "mpeblink": str(a.mpeblink), "train_rows": int(len(tr["blink"])), "history": history, "results": results}
    runs = ROOT / "ml" / "runs"
    runs.mkdir(exist_ok=True)
    (runs / f"{a.run_id}.json").write_text(json.dumps(out, indent=1, default=float))
    return out


if __name__ == "__main__":
    main()
