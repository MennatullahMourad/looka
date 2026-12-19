"""Teacher 3 for Blink v2: bidirectional GRU on per-frame MediaPipe features (no eye pixels).

Decision 2026-12-04 (Menna): teacher 3 = BiGRU on landmark / blendshape features only, trained by us from scratch.
Its errors should differ from teacher 2 (pixels), which is the point of having both in the ensemble.

Input per frame (from ml/common/blink_features, MPEblink train / val at 15 fps, status-0 rows only), F = 12:
  * raw:      ear_left, ear_right, bs_left, bs_right, pitch / 30, yaw / 30, log(iris_px)
  * relative: the same ear_left, ear_right, bs_left, bs_right, log(iris_px) minus their median over the person's
              rows in that clip (removes the person's own eye shape / resting blendshape, as mp-temporal-001 did)
  then standardised with train mean / std (saved in the checkpoint); a value still missing becomes 0 (= train mean).
RT-BENE has no faces, so teacher 3 is trained and validated on MPEblink only. Test is refused by the loader.

Model: Linear(F, 64) + GELU -> 2-layer BiGRU (hidden 64, dropout 0.2) -> Linear(128, 1) = one logit per frame.
Offline teacher: it may look at future frames (bidirectional); the phone student will not.
Training: chunks of 64 consecutive frames of one run (stride 32), BCE with pos_weight = neg / pos, AdamW +
OneCycle (10 % warm-up, then cosine down), small Gaussian noise on the features.
Selection: --select last (default) keeps the weights after the final epoch (no choice on validation);
--select best keeps the best validation PR-AUC epoch (optimistic, only for comparison).
Threshold: 2-fold by clip on validation (teacher2.two_fold_eval), so no number uses a threshold picked on the same clip.

    python -m ml.blink.teacher3 --run-id teacher3-001 --mpeblink ml/data/processed/mpeblink [--epochs 15]
        [--compare k9=ml/checkpoints/t2-s9-a07-seed1.pt]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from ml.blink import teacher2 as t2
from ml.common import metrics as m

ROOT = Path(__file__).resolve().parents[2]
CHUNK, STRIDE = 64, 32
RAW = ("ear_left", "ear_right", "bs_left", "bs_right", "pitch", "yaw", "iris_px")
REL = ("ear_left", "ear_right", "bs_left", "bs_right", "iris_px")
N_FEAT = len(RAW) + len(REL)


# ------------------------------------------------------------------ data
def load_features(root: Path, split: str, with_crops: bool = False, max_clips: int | None = None,
                  allow_test: bool = False) -> dict[str, np.ndarray]:
    """status-0 rows of ml/data/processed/<source>/<split>/*.npz with the feature columns, sorted by
    (clip, person, frame); frame = the 15 fps slot. Crops (left60 / right60) only if with_crops (for CNN baselines)."""
    if split not in ("train", "val") and not (split == "test" and allow_test):
        raise ValueError(f"split {split!r} refused (test is for the final report only)")
    files = sorted((root / split).glob("*.npz"), key=lambda p: (len(p.stem), p.stem))
    files = [f for f in files if not f.name.endswith(".part.npz")][:max_clips]
    keys = ("slot", "person", "blink", *RAW) + (("left60", "right60") if with_crops else ())
    parts = []
    for f in files:
        with np.load(f) as z:
            ok = z["status"] == 0
            d = {k: z[k][ok] for k in keys}
        d["clip"] = np.full(int(ok.sum()), f"{split}/{f.stem}")
        parts.append(d)
    if not parts:
        raise FileNotFoundError(f"no clips in {root / split}")
    rows = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    rows["frame"] = rows.pop("slot").astype(np.int64)
    order = np.lexsort((rows["frame"], rows["person"], rows["clip"]))
    return {k: v[order] for k, v in rows.items()}


def raw_features(rows) -> np.ndarray:
    """(N, N_FEAT) float32 before standardisation; NaN where MediaPipe gave nothing."""
    col = {k: np.asarray(rows[k], np.float32) for k in RAW}
    with np.errstate(divide="ignore", invalid="ignore"):
        col["iris_px"] = np.log(np.where(col["iris_px"] > 0, col["iris_px"], np.nan))
    col["pitch"] = col["pitch"] / 30.0
    col["yaw"] = col["yaw"] / 30.0
    raw = np.stack([col[k] for k in RAW], axis=1)
    rel = np.stack([col[k] for k in REL], axis=1)
    # rows are sorted by (clip, person, frame), so each person-in-clip is one contiguous block
    c, pr = np.asarray(rows["clip"]).astype(str), np.asarray(rows["person"])
    new = np.ones(len(c), bool)
    new[1:] = (c[1:] != c[:-1]) | (pr[1:] != pr[:-1])
    starts = np.flatnonzero(new)
    for a, b in zip(starts, np.r_[starts[1:], len(c)]):
        blk = rel[a:b]
        has = ~np.isnan(blk).all(axis=0)
        med = np.zeros(blk.shape[1], np.float32)
        med[has] = np.nanmedian(blk[:, has], axis=0)
        rel[a:b] = blk - med
    return np.concatenate([raw, rel], axis=1).astype(np.float32)


def fit_norm(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu = np.nanmean(X, axis=0)
    sd = np.nanstd(X, axis=0)
    return np.nan_to_num(mu).astype(np.float32), np.where(np.nan_to_num(sd) > 1e-6, sd, 1.0).astype(np.float32)


def normalise(X: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    return np.nan_to_num((X - mu) / sd, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


# ------------------------------------------------------------------ model
def build_model(n_feat: int = N_FEAT, hidden: int = 64):
    from torch import nn

    class Teacher3(nn.Module):
        def __init__(self):
            super().__init__()
            self.inp = nn.Sequential(nn.Linear(n_feat, hidden), nn.GELU())
            self.gru = nn.GRU(hidden, hidden, num_layers=2, batch_first=True, bidirectional=True, dropout=0.2)
            self.out = nn.Linear(2 * hidden, 1)

        def forward(self, x, lengths=None):  # x: (B, L, F) -> (B, L) logits
            h = self.inp(x)
            if lengths is not None:
                h = nn.utils.rnn.pack_padded_sequence(h, lengths.cpu(), batch_first=True, enforce_sorted=False)
                h, _ = self.gru(h)
                h, _ = nn.utils.rnn.pad_packed_sequence(h, batch_first=True, total_length=x.shape[1])
            else:
                h, _ = self.gru(h)
            return self.out(h).squeeze(-1)

    return Teacher3()


def predict(model, X: np.ndarray, rows, dev, seg: int = CHUNK, ctx: int = 16) -> np.ndarray:
    """Sigmoid score per row; each run is cut in segments with `ctx` frames of context on both sides (close to the
    chunk length seen in training)."""
    import torch

    model.eval()
    out = np.zeros(len(X), np.float32)
    with torch.no_grad():
        for a, b in t2.run_bounds(rows):
            for s in range(a, b, seg):
                e = min(s + seg, b)
                lo, hi = max(a, s - ctx), min(b, e + ctx)
                logit = model(torch.from_numpy(X[lo:hi][None]).to(dev))[0, s - lo:s - lo + (e - s)]
                out[s:e] = torch.sigmoid(logit).cpu().numpy()
    return out


def train(X, y, rows, vals: dict, *, epochs: int, lr: float, batch: int, seed: int, dev, select: str = "last",
          noise: float = 0.05, log=t2._log):
    """vals: name -> (X, rows). Returns (model, history)."""
    import torch
    from torch import nn

    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    model = build_model(X.shape[1]).to(dev)
    y = y.astype(np.float32)
    ch = t2.chunks(rows, CHUNK, STRIDE)
    pos = max(1.0, float(y.sum()))
    pos_weight = torch.tensor((len(y) - pos) / pos, device=dev)
    n_par = sum(p.numel() for p in model.parameters())
    log(f"train rows {len(y):,} (blink {100 * y.mean():.2f} %), chunks {len(ch):,}, pos_weight {pos_weight.item():.1f}, params {n_par:,}")
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    steps = epochs * int(np.ceil(len(ch) / batch))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    best, best_state, history = -1.0, None, []
    for ep in range(epochs):
        model.train()
        t0, tot = time.time(), 0.0
        order = torch.randperm(len(ch), generator=gen).numpy()
        for i in range(0, len(order), batch):
            sel = ch[order[i:i + batch]]
            L = int(sel[:, 1].max())
            idx = np.minimum(sel[:, :1] + np.arange(L)[None], sel[:, :1] + sel[:, 1:] - 1)
            mask = torch.from_numpy(np.arange(L)[None] < sel[:, 1:]).to(dev)
            x = torch.from_numpy(X[idx]).to(dev)
            if noise > 0:
                x = x + noise * torch.randn(x.shape, generator=gen).to(dev)
            t = torch.from_numpy(y[idx]).to(dev)
            logit = model(x, torch.from_numpy(sel[:, 1].copy()))
            loss = nn.functional.binary_cross_entropy_with_logits(logit, t, pos_weight=pos_weight, reduction="none")
            loss = (loss * mask).sum() / mask.sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            tot += loss.item() * len(sel)
        aps = {k: m.average_precision(r["blink"].astype(int), predict(model, Xv, r, dev)) for k, (Xv, r) in vals.items()}
        history.append({"epoch": ep + 1, "loss": tot / len(ch), **{f"pr_auc_{k}": a for k, a in aps.items()}, "sec": time.time() - t0})
        log(f"epoch {ep + 1}/{epochs} loss {tot / len(ch):.4f} " + " ".join(f"{k} PR-AUC {a:.3f}" for k, a in aps.items())
            + f" ({time.time() - t0:.0f} s)")
        score = float(np.mean(list(aps.values()))) if aps else -1.0
        if select == "best" and score > best:
            best, best_state = score, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if select == "best" and best_state is not None:
        model.load_state_dict(best_state)
    return model, history


# ------------------------------------------------------------------ main
def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run-id", default="teacher3-001")
    ap.add_argument("--mpeblink", type=Path, required=True, help="ml/data/processed/mpeblink (train + val)")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--batch", type=int, default=64, help="chunks per step (x64 frames)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--select", choices=("last", "best"), default="last")
    ap.add_argument("--max-clips", type=int, default=None, help="smoke runs only")
    ap.add_argument("--compare", action="append", default=[], help="name=ckpt of a TinyBlinkCNN, e.g. k9=ml/checkpoints/t2-s9-a07-seed1.pt")
    ap.add_argument("--commit", default="uncommitted")
    a = ap.parse_args(argv)
    import torch

    from ml.blink import baselines_v2 as bv

    dev = t2.device()
    tr = load_features(a.mpeblink, "train", max_clips=a.max_clips)
    va = load_features(a.mpeblink, "val", with_crops=bool(a.compare), max_clips=a.max_clips)
    # No clip-name check between train and val: MPEblink numbers its clips per split from 1 (train/1 and val/1 are
    # different videos), so equal names mean nothing. The split itself is MPEblink's official video-level split and
    # the loader refuses "test". Whether actors/movies overlap between train and val is NOT verified (known limit).
    Xtr_raw = raw_features(tr)
    mu, sd = fit_norm(Xtr_raw)
    Xtr, Xva = normalise(Xtr_raw, mu, sd), normalise(raw_features(va), mu, sd)
    t2._log(f"val rows {len(va['blink']):,} (blink {100 * va['blink'].mean():.2f} %), clips train {len(np.unique(tr['clip']))} / val {len(np.unique(va['clip']))}")
    model, history = train(Xtr, tr["blink"], tr, {"mpeblink_val": (Xva, va)}, epochs=a.epochs, lr=a.lr, batch=a.batch,
                           seed=a.seed, dev=dev, select=a.select)
    ckpt = ROOT / "ml" / "checkpoints" / f"{a.run_id}.pt"
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "arch": "linear64 + 2x BiGRU64 + linear", "features": [*RAW, *(f"{k}_rel" for k in REL)],
                "mu": mu, "sd": sd, "select": a.select, "history": history}, ckpt)

    scores = {"teacher3": predict(model, Xva, va, dev), "blendshape": bv.score_blendshape(va), "ear": bv.score_ear(va)}
    for n, p in (c.split("=", 1) for c in a.compare):
        scores[n] = bv.cnn_scorer(Path(p), str(dev))(va)
    results = {n: t2.two_fold_eval(va, np.nan_to_num(s, nan=-1e9)) for n, s in scores.items()}
    sel_txt = "last epoch" if a.select == "last" else "best epoch on val (optimistic)"
    print(f"\n### {a.run_id}: mpeblink_val ({len(va['blink']):,} rows, blink {100 * va['blink'].mean():.2f} %), "
          f"threshold 2-fold on val, selection: {sel_txt}")
    print("| method | PR-AUC | bal. acc | frame F1 | event F1 (overlap) | rate MAE /min | thresholds (half A, half B) |\n|---|---|---|---|---|---|---|")
    for n, r in results.items():
        rate = "-" if np.isnan(r["rate_mae"]) else f"{r['rate_mae']:.2f} ({r['tracks']} tracks)"
        print(f"| {n} | {r['pr_auc']:.3f} | {r['bal_acc']:.3f} | {r['frame_f1']:.3f} | {r['event_f1']:.3f} | {rate} | "
              f"{r['threshold'][0]:.3f}, {r['threshold'][1]:.3f} |")
    out = {"run_id": a.run_id, "commit": a.commit, "device": str(dev), "epochs": a.epochs, "lr": a.lr, "batch": a.batch,
           "seed": a.seed, "select": a.select, "mpeblink": str(a.mpeblink), "train_rows": int(len(tr["blink"])),
           "history": history, "results": {"mpeblink_val": results}}
    runs = ROOT / "ml" / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    (runs / f"{a.run_id}.json").write_text(json.dumps(out, indent=1, default=float))
    return out


if __name__ == "__main__":
    main()
