"""Blink v2, step 1: baseline table on MPEblink VAL at 15 fps (from ml/common/blink_features.py) and RT-BENE fold 2.

Every method gives a per-frame score (higher = more closed). Its decision threshold is chosen on TRAIN data only
(MPEblink train / RT-BENE folds 0+1, best frame F1) and applied unchanged to validation. Metrics (ml/common/metrics):
  pr_auc            frame PR-AUC (threshold-free)
  bal_acc           balanced accuracy of the thresholded frames
  event_f1          event F1, a predicted blink matches a true blink if they overlap (one-to-one)
  rate_mae          blinks/min MAE per person track (tracks >= --min-sec), counted blinks = closed runs of 1..15
                    samples (<= 1 s at 15 fps), as the phone counts; MPEblink only (RT-BENE has no time base here)
Methods
  always_open       score 0 everywhere
  blendshape        mean MediaPipe eyeBlinkLeft/Right (MPEblink)
  ear               minus the mean eye aspect ratio (MPEblink)
  pixel_lr          RT-BENE pixel logistic regression (ml/blink/baseline_pixels.py, L2 0.01 from blink-001)
  k5, k9            our phone models (mpb-cnn-k5-001.pt, t2-s9-a07-seed1.pt), on the 60x36 gray patches
  ext_blinkcnn, ext_blinklint_union   BlinkLinMulT (pip "blinklinmult[onnx]", weights fodorad/blink_detection, MIT),
                    on the 64x64 RGB 2.0x-span crops, mean of the two eyes. PUBLISHED BASELINES ONLY: see the leakage
                    note in docs/DATASETS.md before reading their MPEblink / RT-BENE numbers.
Never reads MPEblink test or RT-BENE fold 3.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

from ml.common import metrics as m

FPS = 15.0
MAX_RUN = 15  # samples: a closure longer than 1 s is not a blink (as the phone)


# ------------------------------------------------------------------ data
def load_processed(root: Path, split: str, max_clips: int | None = None) -> dict[str, np.ndarray]:
    """status-0 rows of one split of ml/data/processed/<source>/<split>/*.npz, sorted by (clip, person, slot);
    `frame` = the 15 fps slot so consecutive samples have consecutive numbers."""
    if split not in ("train", "val"):
        raise ValueError(f"split {split!r} refused (test is for the final report only)")
    files = sorted((root / split).glob("*.npz"), key=lambda p: (len(p.stem), p.stem))[:max_clips]
    parts = []
    for f in files:
        with np.load(f) as z:
            ok = z["status"] == 0
            d = {k: z[k][ok] for k in ("slot", "person", "blink", "ear_left", "ear_right", "bs_left", "bs_right",
                                       "left60", "right60")}
            for side in ("left", "right"):
                if f"{side}64" in z:
                    d[f"{side}64"] = z[f"{side}64"][ok]
                else:  # JPEG storage: keep each row's bytes, decoded only when a model needs them
                    data, off = z[f"jpg_{side}"], z[f"jpg_{side}_off"]
                    blobs = np.empty(len(off) - 1, object)
                    blobs[:] = [data[off[i]:off[i + 1]].tobytes() for i in range(len(off) - 1)]
                    d[f"jpg_{side}"] = blobs[ok]
            d["clip"] = np.full(int(ok.sum()), f"{split}/{f.stem}")
            parts.append(d)
    if not parts:
        raise FileNotFoundError(f"no clips in {root / split}")
    rows = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    rows["frame"] = rows.pop("slot").astype(np.int64)
    order = np.lexsort((rows["frame"], rows["person"], rows["clip"]))
    return {k: v[order] for k, v in rows.items()}


def runs(rows: dict[str, np.ndarray]) -> list[np.ndarray]:
    """Row indices of each unbroken run of consecutive samples of one (clip, person)."""
    c, p, f = rows["clip"], rows["person"], rows["frame"]
    new = np.ones(len(f), bool)
    new[1:] = (c[1:] != c[:-1]) | (p[1:] != p[:-1]) | (f[1:] != f[:-1] + 1)
    starts = np.flatnonzero(new)
    return [np.arange(a, b) for a, b in zip(starts, np.r_[starts[1:], len(f)])]


# ------------------------------------------------------------------ scorers
def score_blendshape(rows):
    return np.nanmean(np.stack([rows["bs_left"], rows["bs_right"]]).astype(np.float64), axis=0)


def score_ear(rows):
    return -np.nanmean(np.stack([rows["ear_left"], rows["ear_right"]]).astype(np.float64), axis=0)


def cnn_scorer(ckpt: Path, device: str = "cpu") -> Callable[[dict], np.ndarray]:
    import torch

    from ml.blink import mpeblink_data as md
    from ml.blink.train_cnn import TinyBlinkCNN
    from ml.blink.train_mpeblink import predict_logits

    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    model = TinyBlinkCNN(ck["width"], in_ch=ck["in_ch"]).to(device)
    model.load_state_dict(ck["state_dict"])
    k, offset = int(ck["temporal"]), float(ck.get("logit_offset", 0.0))

    def score(rows):
        patches = np.stack([rows["left60"], rows["right60"]], axis=1)  # (N, 2, 36, 60), as in training
        logits = predict_logits(model, patches, md.neighbor_index(rows, k), device)
        return 1.0 / (1.0 + np.exp(-(logits.astype(np.float64) - offset)))

    return score


def crops64(rows: dict, side: str, idx: np.ndarray) -> np.ndarray:
    """(len(idx), 64, 64, 3) uint8 RGB square crops of one eye, raw or decoded from JPEG."""
    if f"{side}64" in rows:
        return rows[f"{side}64"][idx]
    import cv2

    return np.stack([cv2.cvtColor(cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
                     for b in rows[f"jpg_{side}"][idx]])


def external_scorer(name: str) -> Callable[[dict], np.ndarray]:
    """BlinkLinMulT model `name` (e.g. "blinkcnn", "blinklint-union"), per unbroken run, mean of the two eyes."""
    from blinklinmult import BlinkDetector  # pip install "blinklinmult[onnx]"

    model = BlinkDetector.from_pretrained(name)

    def score(rows):
        out = np.zeros(len(rows["frame"]))
        for r in runs(rows):
            eyes = []
            for side in ("left", "right"):
                x = crops64(rows, side, r).astype(np.float32).transpose(0, 3, 1, 2) / 255.0  # (T, 3, 64, 64) in [0, 1]
                eyes.append(np.asarray(model.score(x), dtype=np.float64).reshape(-1))
            out[r] = np.mean(eyes, axis=0)
        return out

    return score


# ------------------------------------------------------------------ metrics
def count_blinks(pred_run: np.ndarray) -> int:
    return sum(1 for s, e in m.events_from_frames(pred_run) if e - s <= MAX_RUN)


def evaluate(rows, y, score, thr, *, min_sec: float | None) -> dict[str, float]:
    pred = (score >= thr).astype(np.int8)
    tp = fp = fn = 0
    t_counts, p_counts, minutes = [], [], []
    per_track: dict[tuple, list] = {}
    for r in runs(rows):
        ev = m.event_overlap_metrics(m.events_from_frames(y[r]), m.events_from_frames(pred[r]))
        tp, fp, fn = tp + ev["tp"], fp + ev["fp"], fn + ev["fn"]
        key = (rows["clip"][r[0]], int(rows["person"][r[0]]))
        acc = per_track.setdefault(key, [0, 0, 0])
        acc[0] += len(m.events_from_frames(y[r]))
        acc[1] += count_blinks(pred[r])
        acc[2] += len(r) / FPS / 60.0
    for t, p, mins in per_track.values():
        if min_sec is not None and mins * 60 >= min_sec:
            t_counts.append(t)
            p_counts.append(p)
            minutes.append(mins)
    _, _, ef1 = m.precision_recall_f1(tp, fp, fn)
    return {
        "pr_auc": m.average_precision(y, score),
        "bal_acc": m.balanced_accuracy(y, pred),
        "frame_f1": m.frame_metrics(y, pred)["f1"],
        "event_f1": ef1,
        "rate_mae": m.blink_rate_mae(t_counts, p_counts, minutes) if min_sec is not None and minutes else float("nan"),
        "tracks": len(minutes),
        "threshold": float(thr),
    }


def table(results: dict[str, dict], title: str) -> str:
    lines = [f"### {title}", "", "| method | PR-AUC | bal. acc | frame F1 | event F1 (overlap) | rate MAE /min | threshold (train) |",
             "|---|---|---|---|---|---|---|"]
    for name, r in results.items():
        if "error" in r:
            lines.append(f"| {name} | not run: {r['error']} | | | | | |")
            continue
        rate = "-" if np.isnan(r["rate_mae"]) else f"{r['rate_mae']:.2f} ({r['tracks']} tracks)"
        lines.append(f"| {name} | {r['pr_auc']:.3f} | {r['bal_acc']:.3f} | {r['frame_f1']:.3f} | {r['event_f1']:.3f} | {rate} | {r['threshold']:.4g} |")
    return "\n".join(lines)


def run_methods(train, val, scorers: dict[str, Callable], min_sec) -> dict[str, dict]:
    res = {}
    for name, fn in scorers.items():
        try:
            if name == "always_open":
                s_tr, s_va = np.zeros(len(train["blink"])), np.zeros(len(val["blink"]))
                thr = 0.5
            else:
                s_tr, s_va = fn(train), fn(val)
                thr, _ = m.best_f1_threshold(train["blink"].astype(int), np.nan_to_num(s_tr, nan=-1e9))
            res[name] = evaluate(val, val["blink"].astype(int), np.nan_to_num(s_va, nan=-1e9), thr, min_sec=min_sec)
        except Exception as e:  # one failing method must not hide the others; the table says why
            res[name] = {"error": f"{type(e).__name__}: {e}"[:160]}
        print(name, res[name], flush=True)
    return res


# ------------------------------------------------------------------ RT-BENE fold 2
def rtbene_rows(p) -> dict[str, np.ndarray]:
    """RT-BENE Patches -> rows; frame = number in the patch file name, so neighbouring frames are consecutive."""
    import re

    frame = np.array([int(re.findall(r"\d+", Path(str(f)).stem)[-1]) for f in p.frame], np.int64)
    rows = {"clip": np.asarray(p.subject).astype(str), "person": np.zeros(len(frame), np.int16), "frame": frame,
            "blink": np.asarray(p.y).astype(np.uint8), "left60": p.left, "right60": p.right}
    order = np.lexsort((rows["frame"], rows["clip"]))
    return {k: v[order] for k, v in rows.items()}


def rtbene_table(data_dir: Path | None, ckpts: dict[str, Path], max_subjects: int | None = None) -> dict[str, dict]:
    from ml.blink import baseline_pixels as bp
    from ml.common import rt_bene

    kw = {"size": None, "max_subjects_per_fold": max_subjects}
    if data_dir is not None:
        kw["data_dir"] = data_dir
    train = rtbene_rows(rt_bene.load_patches(folds=(0, 1), **kw))
    val = rtbene_rows(rt_bene.load_patches(folds=(2,), **kw))  # fold 3 never read
    w_b = {}

    def pixel_lr(rows):
        X = bp.patch_features(rows["left60"], rows["right60"])
        if "w" not in w_b:
            w_b["w"] = bp.fit_logreg(bp.patch_features(train["left60"], train["right60"]), train["blink"].astype(int), l2=0.01)
        return bp.predict_score(X, *w_b["w"])

    scorers: dict[str, Callable] = {"always_open": lambda r: np.zeros(len(r["blink"])), "pixel_lr": pixel_lr}
    for name, path in ckpts.items():
        scorers[name] = cnn_scorer(path)
    return run_methods(train, val, scorers, min_sec=None)


# ------------------------------------------------------------------ CLI
def main(argv: Sequence[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--processed", type=Path, help="ml/data/processed/mpeblink (train + val from blink_features)")
    ap.add_argument("--rtbene", action="store_true", help="also the RT-BENE fold-2 table (folds 0+1 for thresholds)")
    ap.add_argument("--rtbene-data", type=Path, default=None)
    ap.add_argument("--ckpt", action="append", default=[], help="name=path, e.g. k5=.../mpb-cnn-k5-001.pt (repeatable)")
    ap.add_argument("--external", default="", help="comma list of BlinkLinMulT models, e.g. blinkcnn,blinklint-union")
    ap.add_argument("--min-sec", type=float, default=20.0)
    ap.add_argument("--max-clips", type=int, default=None)
    ap.add_argument("--max-subjects", type=int, default=None)
    a = ap.parse_args(argv)
    ckpts = {n: Path(p) for n, p in (c.split("=", 1) for c in a.ckpt)}
    out: dict[str, dict] = {}
    if a.processed:
        train, val = load_processed(a.processed, "train", a.max_clips), load_processed(a.processed, "val", a.max_clips)
        scorers: dict[str, Callable] = {"always_open": None, "blendshape": score_blendshape, "ear": score_ear}
        for name, path in ckpts.items():
            scorers[name] = cnn_scorer(path)
        for name in [x.strip() for x in a.external.split(",") if x.strip()]:
            try:
                scorers[f"ext_{name.replace('-', '_')}"] = external_scorer(name)
            except Exception as e:
                out.setdefault("mpeblink_val", {})[f"ext_{name}"] = {"error": f"{type(e).__name__}: {e}"[:160]}
        out["mpeblink_val"] = {**run_methods(train, val, scorers, a.min_sec), **out.get("mpeblink_val", {})}
        print("\n" + table(out["mpeblink_val"], f"MPEblink val, 15 fps ({len(val['blink'])} rows, threshold from train)"))
    if a.rtbene:
        out["rtbene_fold2"] = rtbene_table(a.rtbene_data, ckpts, a.max_subjects)
        print("\n" + table(out["rtbene_fold2"], "RT-BENE fold 2 (threshold from folds 0+1)"))
    return out


if __name__ == "__main__":
    main()
