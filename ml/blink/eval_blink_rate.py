"""Blink RATE error (blinks per minute) per person track on MPEblink VAL at the phone's 15 fps.

Why: the app does not judge single frames; it counts blinks and compares the child's blinks/min with
her own baseline (low_blink). So the number that matters is how far the counted rate is from the true
rate. Frame and event F1 (fps15-001) are only steps towards it.

Inputs (both from earlier Colab runs, VAL only, test never read):
  --scores  scores_fps15-001.npz : the thinned (15 fps) val rows with score_cnn, score_mp_temporal,
            score_mediapipe (ml/blink/eval_fps_mpeblink.py)
  --frames  the processed MPEblink frames: native val labels -> TRUE blinks and observed minutes
Counting, the same way the phone counts (app/android .../CnnBlinkDetector, BlendshapeBlinkDetector):
  * a frame is "closed" when score >= threshold (fixed thresholds below, chosen earlier on native val);
  * a blink = a run of 1..max_closed_frames closed frames (15 at 15 fps = 1 s) that ends with an open
    frame inside the same unbroken run of frames (a gap = MediaPipe lost the face = no decision);
  * mediapipe_app = the hysteresis detector the app uses today (close >= 0.45, open < 0.30) on the mean
    eyeBlink blendshape;
  * truth = blink runs in the native-rate labels of the same track.
Rate = blinks / observed minutes (native status-0 frames / clip fps) for truth and prediction alike.
A track = one person in one clip; tracks shorter than --min-sec are skipped (MPEblink clips are short
movie scenes, so the app's 60 s window is usually longer than a track: the errors here are per track).
Prints MAE, bias, median AE, share within +-3 blinks/min, Pearson r, total counts, and a bootstrap
95 % interval over clips for MAE(cnn) - MAE(other).
--tune (rate15-002): rate15-001 showed that the frame-best threshold over-counts. With --tune each
method's counting rule (hysteresis close / open threshold and the minimum closed run, same grid for all)
is chosen to minimise the rate MAE on half of the val clips and reported on the other half, and the other
way round (2-fold over clips), so no track is scored with a rule chosen on itself. mediapipe_app stays
the app's fixed detector as the reference.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from ml.blink import baseline_mediapipe as bm
from ml.blink import mpeblink_data as md
from ml.common import metrics as m
from ml.common.runlog import RunLogger

# native-val best-F1 thresholds (fps15-001 / mpb-cnn-k5-001: the CNN's is the one in the .tflite json)
THRESHOLDS = {"cnn": 0.2710271795777593, "mp_temporal": 0.6048131584668447, "mediapipe": 0.21905517578125}


def count_closed_runs(closed, max_len: int, min_len: int = 1) -> int:
    """Blinks in one unbroken run: closed runs of length min_len..max_len followed by an open frame."""
    n = 0
    length = 0
    for c in closed:
        if c:
            length += 1
        else:
            if min_len <= length <= max_len:
                n += 1
            length = 0
    return n


def hysteresis_closed(score, close_thr: float = 0.45, open_thr: float = 0.30) -> list[bool]:
    """Closed state of the app's BlendshapeBlinkDetector (close at >= close_thr, open again at < open_thr).
    open_thr == close_thr gives a plain threshold."""
    out = []
    closed = False
    for s in score:
        closed = s >= close_thr if not closed else s >= open_thr
        out.append(closed)
    return out


# ---- counting rule chosen for RATE (rate15-002) ----
# rule = (close_thr, open_thr, min_len): hysteresis on the score, blink = closed run of min_len..max_len frames
CLOSE_GRID = tuple(round(0.10 + 0.05 * i, 2) for i in range(18))  # 0.10 .. 0.95
OPEN_RATIOS = (1.0, 0.8, 0.6)
MIN_LENS = (1, 2)


def rule_grid() -> list[tuple[float, float, int]]:
    return [(c, round(c * r, 4), n) for c in CLOSE_GRID for r in OPEN_RATIOS for n in MIN_LENS]


# rate15-k9-rule (2026-12-04): small grid for the k9 model's own counting rule (max run stays 15 frames = 1 s)
K9_CLOSES = (0.30, 0.35, 0.40, 0.45, 0.50, 0.55)
K9_OPEN_GAPS = (0.05, 0.10)
K9_MIN_LENS = (1, 2, 3)


def k9_rule_grid() -> list[tuple[float, float, int]]:
    return [(c, round(c - g, 2), n) for c in K9_CLOSES for g in K9_OPEN_GAPS for n in K9_MIN_LENS]


GRIDS = {"default": rule_grid, "k9": k9_rule_grid}


def track_mae(counts: dict[str, int], truth: dict[str, dict], keys: Sequence[str]) -> float:
    return float(np.mean([abs(counts.get(k, 0) / truth[k]["minutes"] - truth[k]["blinks"] / truth[k]["minutes"]) for k in keys]))


def fold_report(runs: list[tuple[str, list[float]]], truth: dict[str, dict], min_sec: float, max_len: int,
                grid: list[tuple[float, float, int]], chosen: dict[int, tuple[float, float, int]], folds: int = 2,
                seed: int = 0, fixed: tuple[float, float, int] | None = None) -> dict:
    """Per held-out fold: the rule chosen on the other fold(s), its MAE on this fold (and the fixed rule's, if any);
    whether the folds chose the same rule; and the rule chosen on ALL val tracks (the one to freeze) with its
    in-sample MAE (optimistic: the held-out fold MAEs are the honest estimate)."""
    keys = [k for k, t in truth.items() if t["minutes"] * 60 >= min_sec]
    fold_of = clip_folds([truth[k]["clip"] for k in keys], folds, seed)
    out: dict = {"folds": {}}
    for f in range(folds):
        held = [k for k in keys if fold_of[truth[k]["clip"]] == f]
        row = {"rule": list(chosen[f]), "tracks": len(held), "mae_held_out": track_mae(counts_for_rule(runs, chosen[f], max_len), truth, held)}
        if fixed is not None:
            row["fixed_rule_mae"] = track_mae(counts_for_rule(runs, fixed, max_len), truth, held)
        out["folds"][str(f)] = row
    out["folds_agree"] = len({tuple(chosen[f]) for f in range(folds)}) == 1
    all_counts = [counts_for_rule(runs, rule, max_len) for rule in grid]
    maes = [track_mae(c, truth, keys) for c in all_counts]
    best = int(np.argmin(maes))
    out["final_rule"] = list(grid[best])
    out["final_rule_mae_in_sample"] = maes[best]
    return out


def counts_for_rule(runs: list[tuple[str, list[float]]], rule: tuple[float, float, int], max_len: int) -> dict[str, int]:
    close, open_, min_len = rule
    out: dict[str, int] = {}
    for key, score in runs:
        out[key] = out.get(key, 0) + count_closed_runs(hysteresis_closed(score, close, open_), max_len, min_len)
    return out


def clip_folds(clips: Sequence[str], folds: int = 2, seed: int = 0) -> dict[str, int]:
    u = sorted(set(clips))
    order = np.random.default_rng(seed).permutation(len(u))
    return {u[j]: i % folds for i, j in enumerate(order)}


def tune_cv(runs: list[tuple[str, list[float]]], truth: dict[str, dict], min_sec: float, max_len: int,
            folds: int = 2, seed: int = 0, grid: list[tuple[float, float, int]] | None = None):
    """Choose the counting rule on the other folds' tracks (min MAE of blinks/min), report on the held-out fold.
    Returns (held-out predicted counts per track, chosen rule per fold)."""
    grid = grid or rule_grid()
    keys = [k for k, t in truth.items() if t["minutes"] * 60 >= min_sec]
    fold_of = clip_folds([truth[k]["clip"] for k in keys], folds, seed)
    all_counts = [counts_for_rule(runs, rule, max_len) for rule in grid]
    true_rate = {k: truth[k]["blinks"] / truth[k]["minutes"] for k in keys}
    pred: dict[str, int] = {}
    chosen = {}
    for f in range(folds):
        fit = [k for k in keys if fold_of[truth[k]["clip"]] != f]
        best = min(range(len(grid)), key=lambda g: np.mean([abs(all_counts[g].get(k, 0) / truth[k]["minutes"] - true_rate[k]) for k in fit]))
        chosen[f] = grid[best]
        for k in keys:
            if fold_of[truth[k]["clip"]] == f:
                pred[k] = all_counts[best].get(k, 0)
    return pred, chosen


def track_key(cols: Mapping[str, np.ndarray], idx: int) -> str:
    return f"{cols['clip'][idx]}#{int(cols['person'][idx])}"


def truth_per_track(native: Mapping[str, np.ndarray], fps: Mapping[str, float]) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for run in bm.sequences(native["clip"], native["person"], native["frame"]):
        k = track_key(native, run[0])
        f = fps[str(native["clip"][run[0]])]
        t = out.setdefault(k, {"clip": str(native["clip"][run[0]]), "blinks": 0, "minutes": 0.0})
        t["blinks"] += len(m.events_from_frames(native["blink"][run].astype(int)))
        t["minutes"] += len(run) / f / 60.0
    return out


def predicted_per_track(thin: Mapping[str, np.ndarray], closed: np.ndarray, max_len: int) -> dict[str, int]:
    out: dict[str, int] = {}
    for run in bm.sequences(thin["clip"], thin["person"], thin["frame"]):
        k = track_key(thin, run[0])
        out[k] = out.get(k, 0) + count_closed_runs(closed[run], max_len)
    return out


def rate_errors(truth: dict[str, dict], pred: dict[str, int], min_sec: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    keys = [k for k, t in truth.items() if t["minutes"] * 60 >= min_sec]
    true_rate = np.array([truth[k]["blinks"] / truth[k]["minutes"] for k in keys])
    pred_rate = np.array([pred.get(k, 0) / truth[k]["minutes"] for k in keys])
    clips = np.array([truth[k]["clip"] for k in keys])
    minutes = np.array([truth[k]["minutes"] for k in keys])
    return true_rate, pred_rate, clips, minutes


def summary(true_rate: np.ndarray, pred_rate: np.ndarray, minutes: np.ndarray) -> dict:
    err = pred_rate - true_rate
    r = float(np.corrcoef(true_rate, pred_rate)[0, 1]) if len(err) > 2 and true_rate.std() > 0 and pred_rate.std() > 0 else float("nan")
    return {
        "tracks": int(len(err)),
        "mae": float(np.abs(err).mean()) if len(err) else float("nan"),
        "bias": float(err.mean()) if len(err) else float("nan"),
        "median_ae": float(np.median(np.abs(err))) if len(err) else float("nan"),
        "within_3": float((np.abs(err) <= 3).mean()) if len(err) else float("nan"),
        "pearson_r": r,
        "true_blinks": float((true_rate * minutes).sum()),
        "pred_blinks": float((pred_rate * minutes).sum()),
        "minutes": float(minutes.sum()),
    }


def bootstrap_mae_diff(true_rate, a, b, clips, n=1000, seed=0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    u, inv = np.unique(clips, return_inverse=True)
    rows = [np.flatnonzero(inv == i) for i in range(len(u))]
    d = []
    for _ in range(n):
        idx = np.concatenate([rows[i] for i in rng.integers(0, len(u), len(u))])
        d.append(np.abs(a[idx] - true_rate[idx]).mean() - np.abs(b[idx] - true_rate[idx]).mean())
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def load_thinned(path: Path) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    with np.load(path, allow_pickle=False) as z:
        cols = {k: z[k] for k in ("split", "clip", "person", "frame", "blink", "bs_left", "bs_right")}
        scores = {name: z[f"score_{name}"].astype(np.float64) for name in ("cnn", "mp_temporal", "mediapipe")}
    if set(np.unique(cols["split"].astype(str))) != {"val"}:
        raise ValueError("the scores file must hold val rows only")
    cols["clip"] = cols["clip"].astype(str)
    return cols, scores


def main(argv: Sequence[str] | None = None) -> dict:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--scores", type=Path, required=True, help="scores_fps15-001.npz")
    p.add_argument("--frames", type=Path, required=True, help=".../mpeblink_processed/frames (val labels only)")
    p.add_argument("--fps-file", type=Path, default=None, help="default: <frames>/../mediapipe_scores.npz")
    p.add_argument("--target-fps", type=float, default=15.0)
    p.add_argument("--min-sec", type=float, default=20.0)
    p.add_argument("--max-closed-sec", type=float, default=1.0)
    p.add_argument("--run-id", required=True)
    p.add_argument("--runs-dir", type=Path, default=None)
    p.add_argument("--commit", default=None)
    p.add_argument("--max-clips", type=int, default=None)
    p.add_argument("--bootstrap", type=int, default=1000)
    p.add_argument("--tune", action="store_true", help="rate15-002: choose the counting rule per method on the other half of the clips")
    p.add_argument("--folds", type=int, default=2)
    p.add_argument("--grid", choices=sorted(GRIDS), default="default",
                   help="rule grid for --tune: default (rate15-002) or k9 (rate15-k9-rule: close 0.30-0.55, open close-0.05/0.10, min 1-3)")
    p.add_argument("--tune-methods", default="cnn,mp_temporal,mediapipe", help="comma list of the methods --tune tunes")
    p.add_argument("--phone-rule", default=None,
                   help="close,open,min_len (e.g. 0.45,0.36,2): also count the CNN score with this FIXED rule, "
                        "as the phone does now (CnnBlinkDetector) -> row cnn_phone_rule")
    a = p.parse_args(argv)

    log = RunLogger(a.run_id, runs_dir=a.runs_dir, commit=a.commit,
                    data_version=f"MPEblink (Zenodo 7754768) val, scores at {a.target_fps:g} fps from {a.scores.name}")
    if log.path.exists():
        raise FileExistsError(f"{log.path} already exists - choose a new --run-id")
    fps = md.load_fps(a.fps_file or a.frames.parent / "mediapipe_scores.npz")
    native = md.load_split(a.frames, "val", max_clips=a.max_clips, patches=False)
    native["clip"] = native["clip"].astype(str)
    thin, scores = load_thinned(a.scores)
    if a.max_clips:
        keep = np.isin(thin["clip"], np.unique(native["clip"]))
        thin = {k: v[keep] for k, v in thin.items()}
        scores = {k: v[keep] for k, v in scores.items()}

    truth = truth_per_track(native, fps)
    max_len = max(1, int(round(a.max_closed_sec * a.target_fps)))
    closed = {name: scores[name] >= THRESHOLDS[name] for name in THRESHOLDS}
    closed["mediapipe_app"] = np.zeros(len(thin["frame"]), bool)
    for run in bm.sequences(thin["clip"], thin["person"], thin["frame"]):  # hysteresis restarts after a gap
        closed["mediapipe_app"][run] = hysteresis_closed(bm.blink_score(thin["bs_left"][run], thin["bs_right"][run]))

    res: dict[str, object] = {"min_sec": a.min_sec, "max_closed_frames": max_len, "thresholds": THRESHOLDS}
    rates = {}
    true_rate = clips = minutes = None
    preds = {name: predicted_per_track(thin, c, max_len) for name, c in closed.items()}
    if a.tune:
        # same rule family for every method; mediapipe_app stays the app's fixed detector as the reference
        bs_mean = bm.blink_score(thin["bs_left"], thin["bs_right"])
        source = {"cnn": scores["cnn"], "mp_temporal": scores["mp_temporal"], "mediapipe": bs_mean}
        res["chosen_rules"] = {}
        res["fold_reports"] = {}
        grid = GRIDS[a.grid]()
        fixed = None
        if a.phone_rule:
            fc, fo, fn = (float(x) for x in a.phone_rule.split(","))
            fixed = (fc, fo, int(fn))
        for name in [n.strip() for n in a.tune_methods.split(",") if n.strip()]:
            sc = source[name]
            runs = [(track_key(thin, run[0]), sc[run].tolist()) for run in bm.sequences(thin["clip"], thin["person"], thin["frame"])]
            preds[name], chosen = tune_cv(runs, truth, a.min_sec, max_len, folds=a.folds, grid=grid)
            res["chosen_rules"][name] = {str(f): {"close": c, "open": o, "min_len": n} for f, (c, o, n) in chosen.items()}
            rep = fold_report(runs, truth, a.min_sec, max_len, grid, chosen, folds=a.folds, fixed=fixed if name == "cnn" else None)
            res["fold_reports"][name] = rep
            print(f"{name}: rule chosen per held-out fold {res['chosen_rules'][name]}")
            for f, row in rep["folds"].items():
                extra = f", fixed rule {a.phone_rule} MAE {row['fixed_rule_mae']:.2f}" if "fixed_rule_mae" in row else ""
                print(f"  fold {f} held out ({row['tracks']} tracks): rule {row['rule']} MAE {row['mae_held_out']:.2f}{extra}")
            print(f"  folds agree: {rep['folds_agree']}; rule on ALL val (to freeze): {rep['final_rule']} "
                  f"(in-sample MAE {rep['final_rule_mae_in_sample']:.2f}, optimistic)")
    if a.phone_rule:
        c, o, n = (float(x) for x in a.phone_rule.split(","))
        rule = (c, o, int(n))
        runs = [(track_key(thin, run[0]), scores["cnn"][run].tolist()) for run in bm.sequences(thin["clip"], thin["person"], thin["frame"])]
        preds["cnn_phone_rule"] = counts_for_rule(runs, rule, max_len)
        res["phone_rule"] = {"close": rule[0], "open": rule[1], "min_len": rule[2]}
    for name in preds:
        tr, pr, clips, minutes = rate_errors(truth, preds[name], a.min_sec)
        true_rate = tr
        rates[name] = pr
        res[name] = summary(tr, pr, minutes)
    for other in ("mp_temporal", "mediapipe", "mediapipe_app"):
        res[f"mae_cnn_minus_{other}_ci95"] = bootstrap_mae_diff(true_rate, rates["cnn"], rates[other], clips, n=a.bootstrap)
    durations = np.array([t["minutes"] * 60 for t in truth.values()])
    res["track_seconds"] = {"all": int(len(durations)), ">=20": int((durations >= 20).sum()), ">=30": int((durations >= 30).sum()),
                            ">=60": int((durations >= 60).sum()), "median": float(np.median(durations)) if len(durations) else 0.0}
    res["true_rate_mean"] = float(true_rate.mean()) if true_rate is not None and len(true_rate) else float("nan")

    print(f"MPEblink val at {a.target_fps:g} fps; tracks >= {a.min_sec:g} s: {res['cnn']['tracks']} "
          f"(track lengths: {res['track_seconds']}); true rate mean {res['true_rate_mean']:.1f} blinks/min")
    print("| method | MAE (blinks/min) | bias | median AE | within +-3 | Pearson r | true / counted blinks |")
    print("|---|---|---|---|---|---|---|")
    for name in ("cnn", "mp_temporal", "mediapipe", "mediapipe_app", "cnn_phone_rule"):
        if name not in res:
            continue
        s = res[name]
        print(f"| {name} | {s['mae']:.2f} | {s['bias']:+.2f} | {s['median_ae']:.2f} | {100 * s['within_3']:.0f} % | {s['pearson_r']:.2f} | "
              f"{s['true_blinks']:.0f} / {s['pred_blinks']:.0f} |")
    for other in ("mp_temporal", "mediapipe", "mediapipe_app"):
        lo, hi = res[f"mae_cnn_minus_{other}_ci95"]
        print(f"MAE cnn - {other}: {res['cnn']['mae'] - res[other]['mae']:+.2f} (95 % CI over clips {lo:+.2f} .. {hi:+.2f})")

    log.config.update({"script": "ml/blink/eval_blink_rate.py", "scores": a.scores.name, "target_fps": a.target_fps,
                       "min_sec": a.min_sec, "max_closed_frames": max_len, "thresholds": THRESHOLDS, "max_clips": a.max_clips,
                       "tune": a.tune, "folds": a.folds if a.tune else None, "chosen_rules": res.get("chosen_rules"),
                       "grid": a.grid if a.tune else None, "fold_reports": res.get("fold_reports"),
                       "phone_rule": res.get("phone_rule")})
    log.log_metrics("rate", {f"{n}_{k}": res[n][k] for n in ("cnn", "mp_temporal", "mediapipe", "mediapipe_app")
                             for k in ("mae", "bias", "within_3", "pearson_r")})
    log.log_metrics("rate", {"tracks": res["cnn"]["tracks"], "ci_cnn_minus_mediapipe_app": res["mae_cnn_minus_mediapipe_app_ci95"]})
    if "cnn_phone_rule" in res:
        log.log_metrics("rate", {f"cnn_phone_rule_{k}": res["cnn_phone_rule"][k] for k in ("mae", "bias", "within_3", "pearson_r")})
    log.add_note(("counting rule chosen per method on the OTHER fold of val clips (2-fold over clips), reported on the held-out fold; "
                  if a.tune else "thresholds chosen on native val (optimistic); ")
                 + "MPEblink val only (test not read); per track, tracks shorter than the app's 60 s window; adult movie actors, "
                 "not children; actor overlap train/val not verified")
    if a.max_clips:
        log.add_note(f"SMOKE RUN ({a.max_clips} clips)")
    print(f"\nsaved {log.save()}")
    print(log.to_markdown_row(keys=["rate.cnn_mae", "rate.mp_temporal_mae", "rate.mediapipe_mae", "rate.mediapipe_app_mae", "rate.tracks"]))
    return res


if __name__ == "__main__":
    main()
