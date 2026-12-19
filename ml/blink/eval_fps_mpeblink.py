"""Does the 5-frame blink CNN still win when the camera runs at the PHONE's frame rate (~15 fps)?

Why: mpb-cnn-k5-001 was trained and judged on MPEblink clips at 24-25 fps, where 5 frames = 0.2 s.
The A36 processes about 15 fps (spike runs A/B/C: 14.5-14.9), where 5 frames = 0.33 s and a short
blink has fewer frames. Before exporting the model to the phone we check whether the gain survives.

What it does (MPEblink VAL only; test is never read)
  1. Loads val (eye patches) and keeps the frames a 15 fps camera would see
     (ml/blink/mpeblink_data.thin_to_fps, fps per clip from mediapipe_scores.npz).
  2. Scores, on the SAME thinned rows, with NO retraining:
       * cnn         : the saved checkpoint (default mpb-cnn-k5-001.pt), windows of k thinned frames,
       * mp_temporal : the fair 5-frame MediaPipe baseline (as mp-temporal-001: fitted on MPEblink
                       train at the native rate, L2 chosen on native val), applied to thinned windows,
       * mediapipe   : single-frame blendshape score (as mp-001).
     Both trained models were trained at the native rate, so the comparison stays fair.
  3. Same three at the native rate as a check: the CNN must give back its logged PR-AUC (0.469).
  4. PR-AUC with a 95 % bootstrap interval over clips for cnn - mp_temporal; frame / event F1 and
     false alarms per minute at (a) the best-F1 threshold on the same rows (optimistic, as before)
     and (b) for the CNN, the threshold chosen at the native rate (what an exported model would use).
If the CNN drops a lot at 15 fps, the next step is retraining on thinned train clips (needs the
train clips' fps, which mediapipe_scores.npz does not have).

Usage on Colab: the cell ml/notebooks/eval_fps_mpeblink_colab.py.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

import numpy as np

from ml.blink import baseline_mediapipe as bm
from ml.blink import baseline_mediapipe_temporal as bt
from ml.blink import compare_mpeblink as cmp
from ml.blink import mpeblink_data as md
from ml.blink.baseline_pixels import fit_logreg, predict_score
from ml.common import metrics as m
from ml.common.runlog import RunLogger


def fit_mp_temporal(tr: dict, va: dict, k: int, l2_grid=bt.L2_GRID):
    """The mp-temporal-001 model: fitted on native train, L2 chosen on native val. Returns a scorer."""
    x_tr = bt.features(tr, k)
    mu, sd = x_tr.mean(axis=0), x_tr.std(axis=0)
    sd[sd < 1e-9] = 1.0
    x_tr = (x_tr - mu) / sd
    y_tr, y_va = tr["blink"].astype(int), va["blink"].astype(int)
    x_va = (bt.features(va, k) - mu) / sd
    best = None
    for l2 in l2_grid:
        w, b = fit_logreg(x_tr, y_tr, l2=l2)
        ap = m.average_precision(y_va, predict_score(x_va, w, b))
        if best is None or ap > best[0]:
            best = (ap, l2, w, b)
    _, l2, w, b = best

    def score(rows: dict) -> np.ndarray:
        return predict_score((bt.features(rows, k) - mu) / sd, w, b)

    return score, l2


def cnn_scorer(ckpt_path: Path, device):
    import torch

    from ml.blink.train_cnn import TinyBlinkCNN
    from ml.blink.train_mpeblink import predict_logits

    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = TinyBlinkCNN(ck["width"], in_ch=ck["in_ch"])
    model.load_state_dict(ck["state_dict"])
    model.to(device)
    k, offset = int(ck["temporal"]), float(ck.get("logit_offset", 0.0))

    def score(rows: dict) -> np.ndarray:
        logits = predict_logits(model, rows["patches"], md.neighbor_index(rows, k), device)
        return (1.0 / (1.0 + np.exp(-(logits.astype(np.float64) - offset))))

    return score, k


def judge(rows: dict, scores: dict[str, np.ndarray], fps: dict[str, float], n_boot: int,
          fixed_thr: dict[str, float] | None = None) -> dict:
    y = rows["blink"].astype(int)
    out: dict[str, object] = {"rows": int(len(y)), "clips": int(len(np.unique(rows["clip"]))), "blink_share": float(y.mean())}
    thr = {}
    for name, s in scores.items():
        t, _ = m.best_f1_threshold(y, s)
        thr[name] = t
        out[name] = {"pr_auc": m.average_precision(y, s), **cmp.at_threshold(rows, s, t, fps)}
    for name, t in (fixed_thr or {}).items():
        out[f"{name}_native_thr"] = {"pr_auc": out[name]["pr_auc"], **cmp.at_threshold(rows, scores[name], t, fps)}
    lo, hi, n = cmp.bootstrap_ap_diff(y, scores["cnn"], scores["mp_temporal"], rows["clip"].astype(str), n=n_boot)
    out["diff_cnn_minus_mp_temporal"] = {"pr_auc": out["cnn"]["pr_auc"] - out["mp_temporal"]["pr_auc"], "ci95": [lo, hi], "n": n}
    out["thresholds"] = thr
    return out


def _print(name: str, r: dict) -> None:
    print(f"\n## {name}: {r['rows']:,} rows, {r['clips']} clips, blink {100 * r['blink_share']:.2f} %")
    print("| method | PR-AUC | threshold | frame P | frame R | frame F1 | event F1 | false alarms/min |")
    print("|---|---|---|---|---|---|---|---|")
    for key in ("mediapipe", "mp_temporal", "cnn", "cnn_native_thr"):
        if key in r:
            x = r[key]
            fa = x["event"].get("false_alarms_per_min")
            print(f"| {key} | {x['pr_auc']:.3f} | {x['threshold']:.3f} | {x['frame']['precision']:.3f} | {x['frame']['recall']:.3f} | "
                  f"{x['frame']['f1']:.3f} | {x['event']['f1']:.3f} | {'n/a' if fa is None else f'{fa:.2f}'} |")
    d = r["diff_cnn_minus_mp_temporal"]
    print(f"PR-AUC cnn - mp_temporal {d['pr_auc']:+.3f} (95 % CI over clips {d['ci95'][0]:+.3f} .. {d['ci95'][1]:+.3f}, n={d['n']})")


def main(argv: Sequence[str] | None = None) -> dict:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--frames", type=Path, required=True, help=".../mpeblink_processed/frames")
    p.add_argument("--checkpoint", type=Path, required=True, help="e.g. .../models/mpb-cnn-k5-001.pt")
    p.add_argument("--fps-file", type=Path, default=None, help="default: <frames>/../mediapipe_scores.npz")
    p.add_argument("--target-fps", type=float, default=15.0)
    p.add_argument("--run-id", required=True)
    p.add_argument("--max-clips", type=int, default=None)
    p.add_argument("--bootstrap", type=int, default=500)
    p.add_argument("--runs-dir", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, default=None, help="scores file of the thinned rows (default: next to the checkpoint)")
    p.add_argument("--commit", default=None)
    a = p.parse_args(argv)

    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log = RunLogger(a.run_id, runs_dir=a.runs_dir, commit=a.commit,
                    data_version=f"MPEblink (Zenodo 7754768) status-0 rows, val official split, thinned to {a.target_fps:g} fps")
    if log.path.exists():
        raise FileExistsError(f"{log.path} already exists - choose a new --run-id")
    fps = md.load_fps(a.fps_file or a.frames.parent / "mediapipe_scores.npz")

    cnn, k = cnn_scorer(a.checkpoint, device)
    tr = md.load_split(a.frames, "train", max_clips=a.max_clips, patches=False)
    va = md.load_split(a.frames, "val", max_clips=a.max_clips)
    va_t = md.thin_to_fps(va, fps, a.target_fps)
    src = np.array([fps[str(c)] for c in np.unique(va["clip"])])
    print(f"device {device}, k={k}; val {len(va['blink']):,} rows -> {len(va_t['blink']):,} at {a.target_fps:g} fps "
          f"(clip fps median {np.median(src):.2f}, range {src.min():.2f}-{src.max():.2f})")

    mp_t, l2 = fit_mp_temporal(tr, va, k)
    fps_t = {c: min(f, a.target_fps) for c, f in fps.items()}
    res: dict[str, object] = {"k": k, "mp_temporal_l2": l2, "target_fps": a.target_fps}
    native = {"mediapipe": bm.blink_score(va["bs_left"], va["bs_right"]), "mp_temporal": mp_t(va), "cnn": cnn(va)}
    res["native"] = judge(va, native, fps, a.bootstrap)
    thinned = {"mediapipe": bm.blink_score(va_t["bs_left"], va_t["bs_right"]), "mp_temporal": mp_t(va_t), "cnn": cnn(va_t)}
    res["thinned"] = judge(va_t, thinned, fps_t, a.bootstrap, fixed_thr={"cnn": res["native"]["thresholds"]["cnn"]})
    _print("native fps (check: cnn should match its logged val PR-AUC)", res["native"])
    _print(f"{a.target_fps:g} fps", res["thinned"])

    out_dir = a.out_dir or a.checkpoint.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    dest = out_dir / f"scores_{a.run_id}.npz"
    np.savez_compressed(dest, **{c: v for c, v in va_t.items() if c != "patches"},
                        **{f"score_{n}": s.astype(np.float32) for n, s in thinned.items()},
                        fps_clip=np.array(sorted(fps_t)), fps_value=np.array([fps_t[c] for c in sorted(fps_t)]))

    nat, thn = res["native"], res["thinned"]
    log.config.update({"script": "ml/blink/eval_fps_mpeblink.py", "checkpoint": a.checkpoint.name, "temporal_k": k,
                       "target_fps": a.target_fps, "mp_temporal_l2": l2, "bootstrap": a.bootstrap,
                       "max_clips": a.max_clips, "device": str(device)})
    log.log_metrics("native", {"pr_auc_cnn": nat["cnn"]["pr_auc"], "pr_auc_mp_temporal": nat["mp_temporal"]["pr_auc"],
                               "pr_auc_mp": nat["mediapipe"]["pr_auc"]})
    log.log_metrics("fps", {"pr_auc_cnn": thn["cnn"]["pr_auc"], "pr_auc_mp_temporal": thn["mp_temporal"]["pr_auc"],
                            "pr_auc_mp": thn["mediapipe"]["pr_auc"], "diff_ci95": thn["diff_cnn_minus_mp_temporal"]["ci95"],
                            "f1_cnn": thn["cnn"]["frame"]["f1"], "event_f1_cnn": thn["cnn"]["event"]["f1"],
                            "fa_per_min_cnn": thn["cnn"]["event"].get("false_alarms_per_min"),
                            "event_f1_cnn_native_thr": thn["cnn_native_thr"]["event"]["f1"],
                            "rows": thn["rows"]})
    note = ("MPEblink val only, test not read; no retraining (both models trained at the native rate); thresholds best-F1 "
            "on the same rows except cnn_native_thr; actor overlap train/val not verified")
    if a.max_clips:
        note = f"SMOKE RUN ({a.max_clips} clips per split) - " + note
    log.add_note(note)
    print(f"\nsaved {log.save()} and {dest}")
    print(log.to_markdown_row(keys=["native.pr_auc_cnn", "fps.pr_auc_cnn", "fps.pr_auc_mp_temporal", "fps.pr_auc_mp",
                                    "fps.event_f1_cnn", "fps.fa_per_min_cnn"]))
    return res


if __name__ == "__main__":
    main()
