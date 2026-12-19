"""Blink v2 student: the model that runs on the phone (AI plan, decisions 2026-12-04 / 05 / 06 / 11).

Inputs per window of T = 32 frames at 15 fps (~2.1 s), the prediction is for frame T-1-LOOKAHEAD (LOOKAHEAD = 2,
~0.13 s): the model only sees past frames plus 2 future frames, so it is causal up to a fixed delay.
  crops  (T, 2, 36, 60)  left / right 60x36 gray eye patches (ml/scripts/eye_crop.py), uint8 / 255
  feats  (T, 12)         7 MediaPipe numbers + 5 "relative" ones, causal (see causal_features), standardised
  avail  (T, 2)          1 = crops present, 1 = features present (0 = modality missing / dropped)
Output: one blink probability for the target frame (sigmoid inside the model).
Architecture (ours, from scratch): shared eye CNN (3 conv, 48-d per eye) + feature MLP (32-d) -> 64-d per frame ->
4 causal dilated 1-D conv blocks (dilation 1, 2, 4, 8; receptive field 31 frames) -> head on the last step.
Training data:
  MPEblink train (human labels), RLDD Fold1 pseudo-labels (variant ours | hybrid, label 255 ignored),
  RT-BENE folds 0+1: frame level only, through an auxiliary head on the eye CNN (never reaches the temporal part).
Modality dropout: per window, crops dropped with p 0.15, features dropped with p 0.15 (never both).
Selection: last epoch (no choice on val). Val: MPEblink val, threshold 2-fold by clip (teacher2.two_fold_eval).
Writes ml/checkpoints/<run-id>.pt and ml/runs/<run-id>.json (+ the input spec for the app, blink_v2 draft).

    python -u -m ml.blink.student_v2 --run-id student-v2-ours --pseudo ours --mpeblink ml/data/processed/mpeblink
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from ml.blink import score_rldd as sr
from ml.blink import teacher2 as t2
from ml.blink import teacher3 as t3
from ml.common import metrics as m

ROOT = Path(__file__).resolve().parents[2]
T, LOOKAHEAD = 32, 2
TARGET = T - 1 - LOOKAHEAD
W_MED = 450  # running median over the last 30 s (15 fps) of the same run
FEATURES = [*t3.RAW, *(f"{k}_rel" for k in t3.REL)]
DENSE_FROM = 12  # dense loss on steps 12..31 (each sees >= 13 frames of context)


# ------------------------------------------------------------------ features (exactly what the phone must compute)
def running_median(x: np.ndarray, w: int = W_MED, chunk: int = 4096) -> np.ndarray:
    """Median of x[max(0, i-w+1) .. i] (NaN ignored) for every i: past and current frames only."""
    pad = np.r_[np.full(w - 1, np.nan), x.astype(np.float64)]
    win = np.lib.stride_tricks.sliding_window_view(pad, w)
    out = np.empty(len(x))
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for a in range(0, len(x), chunk):
            out[a:a + chunk] = np.nanmedian(win[a:a + chunk], axis=1)
    return out


def causal_features(rows) -> np.ndarray:
    """(N, 12) float32 before standardisation, computed per run (t2.run_bounds):
    raw: ear_left, ear_right, bs_left, bs_right, pitch/30, yaw/30, log(iris_px)
    rel: ear_left, ear_right, bs_left, bs_right, log(iris_px) minus their running_median over the run so far."""
    col = {k: np.asarray(rows[k], np.float64) for k in t3.RAW}
    with np.errstate(divide="ignore", invalid="ignore"):
        col["iris_px"] = np.log(np.where(col["iris_px"] > 0, col["iris_px"], np.nan))
    col["pitch"], col["yaw"] = col["pitch"] / 30.0, col["yaw"] / 30.0
    raw = np.stack([col[k] for k in t3.RAW], 1)
    rel = np.stack([col[k] for k in t3.REL], 1)
    for a, b in t2.run_bounds(rows):
        for j in range(rel.shape[1]):
            med = running_median(rel[a:b, j])
            rel[a:b, j] = rel[a:b, j] - np.nan_to_num(med, nan=0.0)
    return np.concatenate([raw, rel], 1).astype(np.float32)


def window_index(rows) -> tuple[np.ndarray, np.ndarray]:
    """Per row, the first and one-past-last row of its run (windows never cross runs; edges repeat the edge frame)."""
    lo, hi = np.zeros(len(rows["frame"]), np.int64), np.zeros(len(rows["frame"]), np.int64)
    for a, b in t2.run_bounds(rows):
        lo[a:b], hi[a:b] = a, b
    return lo, hi


def windows(i: np.ndarray, lo: np.ndarray, hi: np.ndarray, rng=None, p_jit: float = 0.0) -> np.ndarray:
    """(B, T) row indices of the windows whose target frame is row i (at position TARGET).
    Training only, p_jit > 0: each step between neighbours is 2 frames (a dropped camera frame) with prob p_jit,
    0 (a repeated frame) with prob p_jit, else 1; the target frame stays at position TARGET."""
    if rng is None or p_jit <= 0:
        idx = i[:, None] - TARGET + np.arange(T)[None]
    else:
        st = rng.choice((0, 1, 2), size=(len(i), T - 1), p=(p_jit, 1 - 2 * p_jit, p_jit))
        off = np.zeros((len(i), T), np.int64)
        off[:, TARGET + 1:] = np.cumsum(st[:, TARGET:], 1)
        off[:, :TARGET] = -np.cumsum(st[:, :TARGET][:, ::-1], 1)[:, ::-1]
        idx = i[:, None] + off
    return np.clip(idx, lo[i][:, None], hi[i][:, None] - 1)


# ------------------------------------------------------------------ model
SIZES = {"small": ((16, 32, 48), 64), "base": ((32, 64, 96, 128), 96),  # eye CNN channels, TCN channels
         "mnv3": ((128,), 96)}  # MobileNetV3-small eye branch (576 -> 128 per eye), ImageNet weights unless pretrained=False


def build_model(size: str = "small", pretrained: bool = True):
    import torch
    from torch import nn
    from torch.nn import functional as F

    widths, ch = SIZES[size]

    class EyeCNN(nn.Module):
        def __init__(self):
            super().__init__()
            def blk(i, o, st):
                return nn.Sequential(nn.Conv2d(i, o, 3, st, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU())
            layers, c = [], 1
            for n, o in enumerate(widths):  # stride 2 for the first 3 layers (36x60 -> 5x8), then stride 1
                layers.append(blk(c, o, 2 if n < 3 else 1))
                c = o
            self.net = nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten())

        def forward(self, x):  # (N, 1, 36, 60) -> (N, widths[-1])
            return self.net(x)

    class MobileEye(nn.Module):
        """torchvision MobileNetV3-small features on one gray eye crop (36x60, no upsampling).
        ImageNet RGB first conv folded to 1 channel (sum over RGB); gray input normalised with ImageNet gray stats."""

        def __init__(self):
            super().__init__()
            from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

            net = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None)
            stem = net.features[0][0]
            conv = nn.Conv2d(1, stem.out_channels, stem.kernel_size, stem.stride, stem.padding, bias=False)
            with torch.no_grad():
                conv.weight.copy_(stem.weight.sum(1, keepdim=True))
            net.features[0][0] = conv
            self.backbone = net.features
            self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(576, widths[-1]), nn.ReLU())

        def forward(self, x):  # (N, 1, 36, 60) in [0, 1] -> (N, 128)
            return self.head(self.backbone((x - 0.449) / 0.226))

    class Block(nn.Module):
        def __init__(self, c, d):
            super().__init__()
            self.d = d
            self.conv = nn.Conv1d(c, c, 3, dilation=d, bias=False)
            self.bn = nn.BatchNorm1d(c)

        def forward(self, h):  # causal: pad on the left only
            return h + F.relu(self.bn(self.conv(F.pad(h, (2 * self.d, 0)))))

    class Student(nn.Module):
        def __init__(self, n_feat=len(FEATURES)):
            super().__init__()
            self.E = 2 * widths[-1]  # both eyes
            self.eye = MobileEye() if size == "mnv3" else EyeCNN()
            self.feat = nn.Sequential(nn.Linear(n_feat, 32), nn.ReLU())
            self.proj = nn.Sequential(nn.Linear(self.E + 32 + 2, ch), nn.ReLU())
            self.tcn = nn.Sequential(*[Block(ch, d) for d in (1, 2, 4, 8)])
            self.head = nn.Linear(ch, 1)
            self.aux = nn.Linear(self.E, 1)  # frame-level head (RT-BENE), not used on the phone

        def embed(self, crops):  # (B, T, 2, 36, 60) -> (B, T, E)
            b, t = crops.shape[:2]
            return self.eye(crops.reshape(b * t * 2, 1, 36, 60)).reshape(b, t, self.E)

        def temporal_all(self, e, feats, avail):  # (B, T) logits; step s predicts frame s - LOOKAHEAD (causal)
            e = e * avail[..., :1]
            f = self.feat(feats) * avail[..., 1:2]
            h = self.proj(torch.cat([e, f, avail], -1)).transpose(1, 2)
            return self.head(self.tcn(h).transpose(1, 2)).squeeze(-1)

        def temporal(self, e, feats, avail):  # last step only = what runs on the phone
            return self.temporal_all(e, feats, avail)[:, -1]

        def forward(self, crops, feats, avail):  # the exported graph: probability of frame T-1-LOOKAHEAD
            return torch.sigmoid(self.temporal(self.embed(crops), feats, avail))

        def aux_logit(self, crops2):  # (N, 2, 36, 60) -> (N,)
            return self.aux(self.eye(crops2.reshape(-1, 1, 36, 60)).reshape(-1, self.E)).squeeze(-1)

    return Student()


# ------------------------------------------------------------------ data
def crops_of(rows) -> np.ndarray:
    return np.stack([rows["left60"], rows["right60"]], 1)  # (N, 2, 36, 60) uint8


def load_rldd(rldd: Path, variant: str, max_clips: int | None = None, soft: bool = False) -> dict:
    parts = []
    for f in sorted((rldd / "all").glob("*.npz"))[:max_clips]:
        if f.name.endswith(".part.npz"):
            continue
        r = sr.load_clip(f)
        with np.load(rldd / "pseudo" / variant / f.name) as z:
            if not (np.array_equal(z["slot"], r["frame"]) and np.array_equal(z["person"], r["person"])):
                raise SystemExit(f"{f.name}: pseudo-labels do not line up with the RLDD rows")
            r["blink"] = z["soft"].astype(np.float32) if soft else z["label"]
        parts.append(r)
    if not parts:
        raise SystemExit(f"no RLDD files in {rldd / 'all'}")
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def predict(model, va, X, dev, batch: int = 512) -> np.ndarray:
    """Probability for every val row; eye embeddings computed once per frame, then the temporal part per window."""
    import torch

    model.eval()
    lo, hi = window_index(va)
    C = crops_of(va)
    with torch.no_grad():
        E = np.concatenate([model.eye(torch.from_numpy(C[a:a + 2048].reshape(-1, 1, 36, 60)).to(dev).float() / 255)
                            .reshape(-1, model.E).cpu().numpy() for a in range(0, len(C), 2048)])
        out = np.empty(len(X), np.float32)
        for a in range(0, len(X), batch):
            i = np.arange(a, min(a + batch, len(X)))
            w = windows(i, lo, hi)
            e, f = torch.from_numpy(E[w]).to(dev), torch.from_numpy(X[w]).to(dev)
            av = torch.ones(len(i), T, 2, device=dev)
            out[i] = torch.sigmoid(model.temporal(e, f, av)).cpu().numpy()
    return out


def augment(C, gen):
    """Training-only photometric + shift augmentation on (B, T, 2, 36, 60) floats in [0, 1].
    Same parameters for all frames of a window (a blink must not look like a lighting change); per eye for light."""
    import torch
    from torch.nn import functional as F

    b, dev = C.shape[0], C.device
    u = lambda *s: torch.rand(*s, device=dev, generator=gen)  # noqa: E731
    gain = 0.6 + 0.8 * u(b, 1, 2, 1, 1)
    bias = -0.15 + 0.3 * u(b, 1, 2, 1, 1)
    gamma = 0.7 + 0.7 * u(b, 1, 2, 1, 1)
    C = (C.clamp(1e-4, 1) ** gamma * gain + bias).clamp(0, 1)
    blur = u(b) < 0.2
    if blur.any():
        x = C[blur].reshape(-1, 1, 36, 60)
        C[blur] = F.avg_pool2d(x, 3, 1, 1, count_include_pad=False).reshape(C[blur].shape)
    C = C + (0.03 * u(b, 1, 1, 1, 1)) * torch.randn(C.shape, device=dev, generator=gen)
    pad = F.pad(C.reshape(b, -1, 36, 60), (3, 3, 2, 2), mode="replicate")
    dx = torch.randint(0, 7, (b,), device=dev, generator=gen).tolist()
    dy = torch.randint(0, 5, (b,), device=dev, generator=gen).tolist()
    C = torch.stack([pad[i, :, dy[i]:dy[i] + 36, dx[i]:dx[i] + 60] for i in range(b)]).reshape(C.shape)
    return C.clamp(0, 1)


def subset(rows: dict, mask: np.ndarray) -> dict:
    return {k: v[mask] for k, v in rows.items()}


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--pseudo", choices=("ours", "hybrid"), required=True)
    ap.add_argument("--mpeblink", type=Path, required=True)
    ap.add_argument("--rldd", type=Path, default=ROOT / "ml" / "data" / "processed" / "rldd_v2")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--per-source", type=int, default=40000, help="windows per epoch from MPEblink and from RLDD")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--size", choices=tuple(SIZES), default="small")
    ap.add_argument("--inner-seed", type=int, default=1, help="fixed inner split (1 = the split of base-soft-001) for every seed")
    ap.add_argument("--no-pretrained", action="store_true", help="mnv3 without ImageNet weights (tests / ablation)")
    ap.add_argument("--soft", action="store_true", help="RLDD target = calibrated teacher probability (all rows), not hard 0/1/255")
    ap.add_argument("--aug", action="store_true", help="photometric + shift augmentation of the eye crops (training only)")
    ap.add_argument("--ema", type=float, default=0.0, help="EMA decay of the weights used for evaluation, e.g. 0.999 (0 = off)")
    ap.add_argument("--pw", choices=("full", "sqrt"), default="full", help="pos_weight = neg/pos or its square root")
    ap.add_argument("--inner", type=float, default=0.0,
                    help="share of MPEblink TRAIN clips held out to pick the best epoch (0 = last epoch); val is never used to pick")
    ap.add_argument("--dense", action="store_true",
                    help="supervise every step s >= DENSE_FROM of the window (frame s - LOOKAHEAD), not only the last one")
    ap.add_argument("--jitter", type=float, default=0.0, help="prob of a dropped / repeated frame per step (training windows)")
    ap.add_argument("--wd", type=float, default=1e-4, help="AdamW weight decay")
    ap.add_argument("--amp", action="store_true", help="bf16 autocast in training on CUDA (faster); evaluation stays fp32")
    ap.add_argument("--no-rtbene", action="store_true", help="smoke runs only")
    ap.add_argument("--max-clips", type=int, default=None, help="smoke runs only")
    ap.add_argument("--commit", default="uncommitted")
    a = ap.parse_args(argv)
    import torch
    from torch import nn

    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    dev = t2.device()

    srcs = {"mpeblink": t3.load_features(a.mpeblink, "train", with_crops=True, max_clips=a.max_clips),
            "rldd": load_rldd(a.rldd, a.pseudo, a.max_clips, a.soft)}
    va = t3.load_features(a.mpeblink, "val", with_crops=True, max_clips=a.max_clips)
    inner = None
    if a.inner > 0:
        clips = np.unique(srcs["mpeblink"]["clip"])
        held = set(np.random.default_rng(a.inner_seed).permutation(clips)[:max(1, int(round(a.inner * len(clips))))])
        mask = np.isin(srcs["mpeblink"]["clip"], list(held))
        inner, srcs["mpeblink"] = subset(srcs["mpeblink"], mask), subset(srcs["mpeblink"], ~mask)
        assert not set(np.unique(inner["clip"])) & set(np.unique(srcs["mpeblink"]["clip"])), "inner / train share a clip"
        print(f"inner holdout (epoch choice, from MPEblink train, split by whole clip): {len(held)} clips, {mask.sum():,} rows; "
              f"train keeps {len(np.unique(srcs['mpeblink']['clip']))} clips", flush=True)
    feats = {k: causal_features(v) for k, v in srcs.items()}
    allX = np.concatenate(list(feats.values()))
    mu, sd = np.nanmean(allX, 0).astype(np.float32), np.nanstd(allX, 0).astype(np.float32)
    sd = np.where(sd > 1e-6, sd, 1.0).astype(np.float32)
    norm = lambda X: np.nan_to_num((X - mu) / sd, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)  # noqa: E731
    data = {}
    for k, r in srcs.items():
        lo, hi = window_index(r)
        lab = np.asarray(r["blink"]).astype(np.float32)
        ok = np.flatnonzero(np.isfinite(lab) & (lab != 255))
        data[k] = {"C": crops_of(r), "X": norm(feats[k]), "y": lab, "lo": lo, "hi": hi, "ok": ok}
        print(f"{k}: rows {len(lab):,}, labelled {len(ok):,}, blink (>= 0.5) {100 * np.mean(lab[ok] >= 0.5):.2f} %, "
              f"mean target {lab[ok].mean():.4f}", flush=True)
    # label sanity: MPEblink (train, inner, val) = human 0/1 only; soft targets only on RLDD
    for name, r in (("mpeblink train", srcs["mpeblink"]), ("mpeblink val", va), *((("mpeblink inner", inner),) if inner is not None else ())):
        if not set(np.unique(r["blink"]).tolist()) <= {0, 1}:
            raise SystemExit(f"{name}: labels must be human 0/1, got {np.unique(r['blink'])[:10]}")
    rl = np.asarray(srcs["rldd"]["blink"], np.float64)
    if a.soft and not (np.nanmin(rl) >= 0 and np.nanmax(rl) <= 1):
        raise SystemExit("rldd soft targets outside [0, 1]")
    if not a.soft and not set(np.unique(rl).tolist()) <= {0, 1, 255}:
        raise SystemExit("rldd hard pseudo-labels must be 0 / 1 / 255")
    print(f"labels: MPEblink human 0/1 (train, inner, val); RLDD {'soft teacher probabilities' if a.soft else 'hard 0/1/255'}", flush=True)
    Xva = norm(causal_features(va))
    Xin = norm(causal_features(inner)) if inner is not None else None
    rt = None
    if not a.no_rtbene:
        from ml.blink import baselines_v2 as bv
        from ml.common import rt_bene

        r = bv.rtbene_rows(rt_bene.load_patches(folds=(0, 1), size=None))
        rt = {"C": crops_of(r), "y": np.asarray(r["blink"]).astype(np.float32)}
        print(f"rtbene (aux head only): rows {len(rt['y']):,}, blink {100 * rt['y'].mean():.2f} %", flush=True)

    ys = np.concatenate([d["y"][d["ok"]] for d in data.values()])
    ratio = (ys < 0.5).sum() / max((ys >= 0.5).sum(), 1)
    pw = torch.tensor(float(np.sqrt(ratio) if a.pw == "sqrt" else ratio), device=dev)
    pw_aux = torch.tensor(((rt["y"] == 0).sum() / max(rt["y"].sum(), 1)) if rt else 1.0, device=dev)
    model = build_model(a.size, pretrained=not a.no_pretrained).to(dev)
    import copy

    ema = copy.deepcopy(model).eval() if a.ema > 0 else None
    gen = torch.Generator(device=dev).manual_seed(a.seed)
    best = {"score": -1.0, "epoch": 0, "state": None}
    print(f"params {sum(p.numel() for p in model.parameters()):,}, pos_weight {pw.item():.1f}", flush=True)
    steps_per_epoch = int(np.ceil(2 * a.per_source / a.batch))
    if a.size == "mnv3":  # pretrained backbone learns 10x slower than the new layers
        bb = {id(p) for p in model.eye.backbone.parameters()}
        groups = [{"params": [p for p in model.parameters() if id(p) in bb], "lr": a.lr * 0.1},
                  {"params": [p for p in model.parameters() if id(p) not in bb], "lr": a.lr}]
    else:
        groups = [{"params": list(model.parameters()), "lr": a.lr}]
    opt = torch.optim.AdamW(groups, lr=a.lr, weight_decay=a.wd)
    dtype_dev = torch.device(dev).type
    use_amp = a.amp and dtype_dev == "cuda"
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[g["lr"] for g in groups], total_steps=a.epochs * steps_per_epoch,
                                                pct_start=0.1)
    bce = nn.functional.binary_cross_entropy_with_logits
    history = []
    for ep in range(a.epochs):
        model.train()
        t0, tot = time.time(), 0.0
        pick = np.concatenate([np.stack([np.full(n, j), rng.choice(d["ok"], n)], 1)
                               for j, (d, n) in enumerate(zip(data.values(), [a.per_source] * 2))])
        rng.shuffle(pick)
        dl = list(data.values())
        for s in range(steps_per_epoch):
            sel = pick[s * a.batch:(s + 1) * a.batch]
            if not len(sel):
                break
            C, X, y = [], [], []
            for j in (0, 1):
                i = sel[sel[:, 0] == j, 1]
                if not len(i):
                    continue
                d = dl[j]
                w = windows(i, d["lo"], d["hi"], rng, a.jitter)
                C.append(d["C"][w]), X.append(d["X"][w]), y.append(d["y"][w])  # (b, T) labels of every window frame
            C = torch.from_numpy(np.concatenate(C)).to(dev).float() / 255
            if a.aug:
                C = augment(C, gen)
            X, y = torch.from_numpy(np.concatenate(X)).to(dev), torch.from_numpy(np.concatenate(y)).to(dev).float()
            av = torch.ones(len(y), 1, 2, device=dev)
            u = torch.rand(len(y), device=dev)
            av[u < 0.15, 0, 0] = 0.0  # drop crops
            av[(u >= 0.15) & (u < 0.30), 0, 1] = 0.0  # drop features
            av = av.expand(-1, T, -1).contiguous()
            with torch.autocast(device_type=dtype_dev, dtype=torch.bfloat16, enabled=use_amp):
                logits = model.temporal_all(model.embed(C), X, av)
            logits = logits.float()
            if a.dense:
                steps = torch.arange(DENSE_FROM, T, device=dev)
                tgt = y[:, steps - LOOKAHEAD]
                lg = logits[:, steps]
            else:
                tgt, lg = y[:, TARGET:TARGET + 1], logits[:, -1:]
            ok = torch.isfinite(tgt) & (tgt != 255)
            per = bce(lg, torch.where(ok, tgt, torch.zeros_like(tgt)), pos_weight=pw, reduction="none")
            loss = (per * ok).sum() / ok.sum().clamp(min=1)
            if rt is not None:
                j = rng.integers(0, len(rt["y"]), 64)
                c2 = torch.from_numpy(rt["C"][j]).to(dev).float() / 255
                if a.aug:
                    c2 = augment(c2[:, None], gen)[:, 0]
                with torch.autocast(device_type=dtype_dev, dtype=torch.bfloat16, enabled=use_amp):
                    al = model.aux_logit(c2)
                loss = loss + 0.5 * bce(al.float(), torch.from_numpy(rt["y"][j]).to(dev), pos_weight=pw_aux)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            if ema is not None:
                with torch.no_grad():
                    for pe, pm in zip(ema.parameters(), model.parameters()):
                        pe.mul_(a.ema).add_(pm.detach(), alpha=1 - a.ema)
                    for be, bm in zip(ema.buffers(), model.buffers()):
                        be.copy_(bm)
            tot += loss.item()
        ev = ema if ema is not None else model
        p = predict(ev, va, Xva, dev)
        ap_val = m.average_precision(va["blink"].astype(int), p)
        h = {"epoch": ep + 1, "loss": tot / steps_per_epoch, "pr_auc_val": ap_val, "sec": time.time() - t0}
        msg = ""
        if inner is not None:
            h["pr_auc_inner"] = m.average_precision(inner["blink"].astype(int), predict(ev, inner, Xin, dev))
            msg = f" inner PR-AUC {h['pr_auc_inner']:.3f}"
            if h["pr_auc_inner"] > best["score"]:
                best = {"score": h["pr_auc_inner"], "epoch": ep + 1, "state": copy.deepcopy(ev.state_dict())}
                (ROOT / "ml" / "checkpoints").mkdir(parents=True, exist_ok=True)
                torch.save({"state_dict": best["state"], "epoch": ep + 1, "size": a.size, "inner_pr_auc": best["score"]},
                           ROOT / "ml" / "checkpoints" / f"{a.run_id}.best.pt")  # survives Ctrl+C
                msg += " *"
        history.append(h)
        ck = ROOT / "ml" / "checkpoints"
        ck.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": ev.state_dict(), "epoch": ep + 1, "size": a.size}, ck / f"{a.run_id}.last.pt")  # crash insurance
        print(f"epoch {ep + 1}/{a.epochs} loss {tot / steps_per_epoch:.4f}{msg} | mpeblink_val PR-AUC {ap_val:.3f} (monitor only) "
              f"({time.time() - t0:.0f} s)", flush=True)

    last = {}
    if best["state"] is not None:
        last = {"epoch": a.epochs, "results": t2.two_fold_eval(va, np.nan_to_num(p, nan=-1e9))}
        ev.load_state_dict(best["state"])
        p = predict(ev, va, Xva, dev)
        print(f"chosen epoch {best['epoch']} (best inner PR-AUC {best['score']:.3f}); last epoch event F1 "
              f"{last['results']['event_f1']:.3f}, rate MAE {last['results']['rate_mae']:.2f}", flush=True)
    model = ev

    res = t2.two_fold_eval(va, np.nan_to_num(p, nan=-1e9))
    rate = "-" if np.isnan(res["rate_mae"]) else f"{res['rate_mae']:.2f} ({res['tracks']} tracks)"
    chosen = f"epoch {best['epoch']} chosen on inner train holdout" if best["state"] is not None else "last epoch"
    print(f"\n### {a.run_id}: mpeblink_val ({len(va['blink']):,} rows), {chosen}, threshold 2-fold on val\n"
          f"PR-AUC {res['pr_auc']:.3f} | bal. acc {res['bal_acc']:.3f} | frame F1 {res['frame_f1']:.3f} | "
          f"event F1 {res['event_f1']:.3f} | rate MAE {rate}")
    spec = {"model": "blink_v2", "run_id": a.run_id, "size": a.size, "fps": 15, "frames_per_window": T, "lookahead_frames": LOOKAHEAD,
            "predicts_frame_index_in_window": TARGET, "causal": True,
            "inputs": {"crops": {"shape": [1, T, 2, 36, 60], "dtype": "float32", "range": "uint8 / 255",
                                 "eye_order": ["left (subject's)", "right (subject's)"],
                                 "recipe": "ml/scripts/eye_crop.py (parity: EyeCropGoldenTest)"},
                       "feats": {"shape": [1, T, len(FEATURES)], "dtype": "float32", "order": FEATURES,
                                 "raw_transform": "pitch/30, yaw/30, iris_px -> log", "rel": f"value minus running median of the last {W_MED} frames of the same service run (NaN ignored; past+current only)",
                                 "standardise": {"mean": [float(v) for v in mu], "std": [float(v) for v in sd]}, "missing": "0 after standardising"},
                       "avail": {"shape": [1, T, 2], "dtype": "float32", "meaning": ["crops present", "features present"]}},
            "window_edges": "inside one service run; before the first frame repeat the first frame",
            "output": "blink probability of the target frame (sigmoid inside the model)",
            "counting_rule": "to be fixed on val (Dec 13)", "calibration": "to be added with the export"}
    ck = ROOT / "ml" / "checkpoints"
    ck.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "spec": spec, "history": history, "pseudo": a.pseudo, "size": a.size, "soft": a.soft}, ck / f"{a.run_id}.pt")
    out = {"run_id": a.run_id, "commit": a.commit, "pseudo": a.pseudo, "size": a.size, "soft": a.soft, "aug": a.aug,
           "dense": a.dense, "jitter": a.jitter, "wd": a.wd, "amp": a.amp, "lr": a.lr,
           "ema": a.ema, "pw": a.pw, "inner": a.inner, "inner_seed": a.inner_seed, "seed": a.seed, "chosen_epoch": best["epoch"] or a.epochs, "last_epoch": last, "epochs": a.epochs, "per_source": a.per_source,
           "history": history, "results": {"mpeblink_val": res}, "spec": spec}
    runs = ROOT / "ml" / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    (runs / f"{a.run_id}.json").write_text(json.dumps(out, indent=1, default=float))
    # per-row val scores of the chosen model (numbers only, gitignored): input of the counting-rule / ensemble step
    np.savez_compressed(runs / f"{a.run_id}.val_scores.npz", clip=np.asarray(va["clip"]).astype(str), person=va["person"],
                        frame=va["frame"], blink=va["blink"], score=np.asarray(p, np.float32))
    return out


if __name__ == "__main__":
    main()
