"""E1 (AI plan, decided 2026-12-11/12 before any result): counting rule + per-blink recall / precision on the
SAME MPEblink v2 val rows for every model, and the approved_for_main table for the app.

Counting rule, family "peak" (Manager review 2026-12-13, item A; the default), all causal (phone-friendly):
  1. smooth: mean of the last w frames (w = 1 or 3; no look-ahead);
  2. per-person running baseline: x = smoothed score - median of the last 900 frames (60 s at 15 fps) of the same
     unbroken run (past + current only; at the start of a run the median of what was seen so far);
  3. a blink = a region where x >= thr lasting min_len .. 15 frames (15 = 1 s, as baselines_v2.MAX_RUN);
  4. refractory period: a region starting <= R frames after the end of the previous counted blink is merged into
     it (one blink, not two).
  Rule = ("peak", thr, w, R, min_len); grid thr 0.05 .. 0.90 (step 0.05), w 1 / 3, R 0 / 2 / 4, min_len 1 / 2.
  Family "hyst" (the app's way, kept for the fixed app rules and for comparison): ("hyst", close, open, min_len),
  hysteresis closed when score >= close until score < open, blink = closed run of min_len .. 15 frames.
  A per-person baseline is standard practice; it is not claimed as new (EP4105827 note in PROJECT.md).
Per-blink metrics (headline): matching rule metrics.match_events_overlap (>= 1 frame overlap, one-to-one);
  recall = found true blinks / true blinks, precision = real blinks / detected blinks, F1. A strict IoU >= 0.5
  F1 is reported next to it. Rate MAE: |counted - true| blinks/min per (clip, person) track of >= 20 s.
Rule choice, fixed before results: on the choosing half, the rule with the highest event F1; among rules
  within 0.01 of that F1, the one with the lowest rate MAE. The same family and grid for every model
  (v2, k9, teachers, blendshape). Tuning data: MPEblink val (+ Eyeblink8 once converted); children's data never.
Protocol: 2-fold by clip with the split of teacher2.two_fold_eval (seed 0): rule chosen on one half, metrics on
  the other, both ways; numbers = union of the two held-out halves. "final rule" = chosen on all val rows
  (the one to freeze for the phone; its in-sample numbers are optimistic and only printed as such).
App rules (fixed, not tuned): blendshape 0.30 / 0.18 / 1, k9 0.45 / 0.36 / 2 (App chat, 2026-12-11).
CIs: 1000 bootstrap resamples of val clips (paired across models). approved_for_main = the v2 model beats BOTH
  app-rule baselines on BOTH event F1 and rate MAE (point estimates; CIs printed next to them) (Menna, 2026-12-11).
Test split: never read (teacher3.load_features refuses it).

    python -u -m ml.blink.counting_eval --mpeblink ml/data/processed/mpeblink --run-id counting-001 --v2 base_soft \\
        --model blendshape=blendshape --model k9=cnn:ml/checkpoints/t2-s9-a07-seed1.pt \\
        --model teacher2=teacher2:ml/checkpoints/teacher2-002.pt --model teacher3=teacher3:ml/checkpoints/teacher3-001.pt \\
        --model base_soft=student:ml/checkpoints/student-v2-base-soft-001.pt
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ml.blink import baselines_v2 as bv
from ml.blink import teacher3 as t3
from ml.common import metrics as m

ROOT = Path(__file__).resolve().parents[2]
MAX_RUN, FPS, MIN_SEC = bv.MAX_RUN, bv.FPS, 20.0
APP_RULES = {"blendshape": ("hyst", 0.30, 0.18, 1), "k9": ("hyst", 0.45, 0.36, 2)}
TIE_F1 = 0.01
BASE_WIN = 900  # 60 s at 15 fps


def grid(family: str = "peak") -> list[tuple]:
    if family == "hyst":
        closes = [round(0.10 + 0.05 * i, 2) for i in range(18)]
        return [("hyst", c, round(c * r, 4), n) for c in closes for r in (1.0, 0.8, 0.6) for n in (1, 2, 3)]
    thrs = [round(0.05 + 0.05 * i, 2) for i in range(18)]
    return [("peak", t, w, rr, n) for t in thrs for w in (1, 3) for rr in (0, 2, 4) for n in (1, 2)]


def causal_mean(x: np.ndarray, w: int) -> np.ndarray:
    if w <= 1:
        return x.astype(np.float64)
    x = x.astype(np.float64)
    ok = np.isfinite(x)
    c = np.cumsum(np.r_[0.0, np.where(ok, x, 0.0)])
    k = np.cumsum(np.r_[0, ok.astype(np.int64)])
    i = np.arange(1, len(x) + 1)
    lo = np.maximum(i - w, 0)
    cnt = k[i] - k[lo]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(cnt > 0, (c[i] - c[lo]) / np.maximum(cnt, 1), np.nan)  # NaN frames are skipped, not spread


def baseline_x(score: np.ndarray, runs, w: int, tracks=None) -> np.ndarray:
    """Smoothed score (inside each unbroken run) minus its causal running median over the last BASE_WIN frames of
    the same person track (as on the phone, a lost face does not reset the person's history)."""
    from ml.blink.student_v2 import running_median

    sm = np.zeros(len(score))
    for r in runs:
        sm[r] = causal_mean(score[r], w)
    out = np.zeros(len(score))
    for t in (tracks if tracks is not None else runs):
        out[t] = sm[t] - running_median(sm[t], BASE_WIN)
    return out


def peak_events(x: np.ndarray, thr: float, refractory: int, min_len: int) -> list[tuple[int, int]]:
    ev = []
    for s, e in m.events_from_frames((x >= thr).astype(np.int8)):
        if ev and s - ev[-1][1] <= refractory:
            ev[-1] = (ev[-1][0], e)  # flicker inside the refractory period: same blink
        else:
            ev.append((s, e))
    return [(s, e) for s, e in ev if min_len <= e - s <= MAX_RUN]


def hysteresis(score: np.ndarray, close: float, open_: float) -> np.ndarray:
    out = np.zeros(len(score), np.int8)
    closed = False
    for i, s in enumerate(score):
        closed = s >= (open_ if closed else close)
        out[i] = closed
    return out


def blink_events(score: np.ndarray, rule, x_by_w: dict | None = None) -> list[tuple[int, int]]:
    """Events of one run. "hyst" uses the raw score; "peak" uses x_by_w[w] (baseline-subtracted, same run slice)."""
    if rule[0] == "hyst":
        _, close, open_, min_len = rule
        return [(s, e) for s, e in m.events_from_frames(hysteresis(score, close, open_)) if min_len <= e - s <= MAX_RUN]
    _, thr, w, refractory, min_len = rule
    return peak_events(x_by_w[w], thr, refractory, min_len)


# ------------------------------------------------------------------ per-rule statistics
def thin_to_fps(rows: dict, fps_sim: float) -> dict:
    """Simulate a slower phone camera on 15 fps rows: 12 fps = drop every 5th frame (frame % 5 == 4) and renumber the
    kept frames consecutively (frame - frame // 5), so a gap in the original stays a gap. Labels are thinned with the
    frames. Only 15 (no change) and 12 are supported."""
    if fps_sim == FPS:
        return rows
    if fps_sim != 12:
        raise SystemExit("--fps-sim supports 15 and 12 only")
    f = np.asarray(rows["frame"]).astype(np.int64)
    keep = (f % 5) != 4
    out = {k: np.asarray(v)[keep] for k, v in rows.items()}
    out["frame"] = f[keep] - f[keep] // 5
    return out


def prepare(rows, fps: float = FPS) -> dict:
    """Runs, true events per run, clip id of each run, tracks (clip, person) with their minutes (rows / fps)."""
    runs = bv.runs(rows)
    y = rows["blink"].astype(int)
    clip = np.asarray(rows["clip"]).astype(str)
    person = np.asarray(rows["person"]).astype(int)
    track_of_run = [(clip[r[0]], int(person[r[0]])) for r in runs]
    minutes: dict[tuple, float] = {}
    true_n: dict[tuple, int] = {}
    for r, k in zip(runs, track_of_run):
        minutes[k] = minutes.get(k, 0.0) + len(r) / fps / 60.0
        true_n[k] = true_n.get(k, 0) + len(m.events_from_frames(y[r]))
    return {"runs": runs, "true": [m.events_from_frames(y[r]) for r in runs], "track": track_of_run,
            "clip_of_run": [k[0] for k in track_of_run], "minutes": minutes, "true_n": true_n,
            "clips": sorted(set(clip.tolist())), **_index(rows, runs, y, track_of_run)}


def _index(rows, runs, y, track_of_run) -> dict:
    """Vector helpers: run id per row, run starts, track row groups, true events per run (global coordinates)."""
    n = len(y)
    run_id = np.zeros(n, np.int64)
    for i, r in enumerate(runs):
        run_id[r] = i
    keys = {}
    for i, k in enumerate(track_of_run):
        keys.setdefault(k, []).append(i)
    tracks = [np.concatenate([runs[i] for i in idx]) for idx in keys.values()]
    true_g = [[(r[0] + s, r[0] + e) for s, e in m.events_from_frames(y[r])] for r in runs]
    return {"run_id": run_id, "run_start": np.array([r[0] for r in runs], np.int64), "tracks": tracks, "true_g": true_g}


def global_events(mask: np.ndarray, run_id: np.ndarray, run_start: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(starts, stops) of True runs of mask over all rows, cut at run boundaries."""
    d = np.diff(np.r_[0, mask.astype(np.int8), 0])
    st, sp = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    b = run_start[1:]
    cut = b[mask[b] & mask[b - 1]] if len(b) else b
    if len(cut):
        st, sp = np.sort(np.r_[st, cut]), np.sort(np.r_[sp, cut])
    return st, sp


def x_cache(prep: dict, score: np.ndarray) -> dict[int, np.ndarray]:
    return {w: baseline_x(score, prep["runs"], w, prep.get("tracks")) for w in (1, 3)}


def peak_events_by_run(prep: dict, x: np.ndarray, thr: float, refractory: int, min_len: int) -> dict[int, list]:
    """Same result as peak_events on every run, computed on all rows at once."""
    st, sp = global_events(x >= thr, prep["run_id"], prep["run_start"])
    rid = prep["run_id"][st] if len(st) else st
    out: dict[int, list] = {}
    prev_r, cur = -1, None
    for s0, e0, r in zip(st.tolist(), sp.tolist(), rid.tolist()):
        if r == prev_r and cur is not None and s0 - cur[1] <= refractory:
            cur[1] = e0
            continue
        if cur is not None:
            out.setdefault(prev_r, []).append(tuple(cur))
        cur, prev_r = [s0, e0], r
    if cur is not None:
        out.setdefault(prev_r, []).append(tuple(cur))
    return {r: [(s0, e0) for s0, e0 in ev if min_len <= e0 - s0 <= MAX_RUN] for r, ev in out.items()}


def rule_stats(prep: dict, score: np.ndarray, rule, xs: dict | None = None) -> dict:
    """Per clip: tp, fp, fn (overlap), tp_iou (IoU >= 0.5); per track: predicted blink count."""
    per_clip: dict[str, np.ndarray] = {}
    pred_n: dict[tuple, int] = {}
    if rule[0] == "peak":
        if xs is None:
            xs = x_cache(prep, score)
        _, thr, w, refr, min_len = rule
        by_run = peak_events_by_run(prep, xs[w], thr, refr, min_len)
        for i, k in enumerate(prep["track"]):
            te, pe = prep["true_g"][i], by_run.get(i, [])
            acc = per_clip.setdefault(k[0], np.zeros(4, np.int64))
            pred_n[k] = pred_n.get(k, 0) + len(pe)
            if not te and not pe:
                continue
            tp = len(m.match_events_overlap(te, pe)) if te and pe else 0
            tpi = len(m.match_events(te, pe, 0.5)) if te and pe else 0
            acc += (tp, len(pe) - tp, len(te) - tp, tpi)
        return {"clip": per_clip, "pred_n": pred_n}
    for r, te, k in zip(prep["runs"], prep["true"], prep["track"]):
        pe = blink_events(score[r], rule)
        tp = len(m.match_events_overlap(te, pe))
        tpi = len(m.match_events(te, pe, 0.5))
        acc = per_clip.setdefault(k[0], np.zeros(4, np.int64))
        acc += (tp, len(pe) - tp, len(te) - tp, tpi)
        pred_n[k] = pred_n.get(k, 0) + len(pe)
    return {"clip": per_clip, "pred_n": pred_n}


def summarize(prep: dict, stats: dict, clips) -> dict:
    """Metrics over the given clips (counts summed; rate MAE over tracks >= 20 s of those clips)."""
    clips = set(clips)
    c = np.sum([v for k, v in stats["clip"].items() if k in clips] or [np.zeros(4, np.int64)], axis=0)
    tp, fp, fn, tpi = (int(x) for x in c)
    p, r, f1 = m.precision_recall_f1(tp, fp, fn)
    _, _, f1_iou = m.precision_recall_f1(tpi, (tp + fp) - tpi, (tp + fn) - tpi)  # same events, IoU >= 0.5 matching
    errs = track_errors(prep, stats, clips)
    return {"recall": r, "precision": p, "event_f1": f1, "event_f1_iou50": f1_iou, "tp": tp, "fp": fp, "fn": fn,
            "rate_mae": float(np.mean(list(errs.values()))) if errs else float("nan"), "tracks": len(errs)}


def track_errors(prep: dict, stats: dict, clips) -> dict[tuple, float]:
    out = {}
    for k, mins in prep["minutes"].items():
        if k[0] in clips and mins * 60 >= MIN_SEC:
            out[k] = abs(stats["pred_n"].get(k, 0) - prep["true_n"][k]) / mins
    return out


def choose(prep: dict, all_stats: list[dict], rules, clips) -> int:
    """Index of the rule: best event F1 on `clips`, then lowest rate MAE among rules within TIE_F1 of it."""
    s = [summarize(prep, st, clips) for st in all_stats]
    f1 = np.array([x["event_f1"] for x in s])
    mae = np.array([x["rate_mae"] if np.isfinite(x["rate_mae"]) else np.inf for x in s])
    ok = np.flatnonzero(f1 >= f1.max() - TIE_F1)
    return int(ok[np.argmin(mae[ok])])


def halves(clips: list[str], seed: int = 0) -> tuple[set, set]:
    """Same split as teacher2.two_fold_eval: first half of a seed-0 permutation of the unique clips."""
    ug = np.unique(np.asarray(clips))
    a = set(np.random.default_rng(seed).permutation(ug)[: len(ug) // 2].tolist())
    return a, set(ug.tolist()) - a


def evaluate_tuned(prep: dict, score: np.ndarray, rules=None) -> dict:
    """2-fold by clip; held-out per-clip / per-track stats (for CIs) and the final rule chosen on all val."""
    rules = rules or grid()
    xs = x_cache(prep, score) if any(r[0] == "peak" for r in rules) else None
    all_stats = []
    for i, r in enumerate(rules):
        all_stats.append(rule_stats(prep, score, r, xs))
        if (i + 1) % 54 == 0 or i + 1 == len(rules):
            print(f"  rules {i + 1}/{len(rules)}", flush=True)
    a, b = halves(prep["clips"])
    held = {"clip": {}, "pred_n": {}}
    folds = []
    for pick, apply in ((a, b), (b, a)):
        i = choose(prep, all_stats, rules, pick)
        folds.append(list(rules[i]))
        st = all_stats[i]
        held["clip"].update({k: v for k, v in st["clip"].items() if k in apply})
        held["pred_n"].update({k: v for k, v in st["pred_n"].items() if k[0] in apply})
    j = choose(prep, all_stats, rules, prep["clips"])
    return {"held": held, "metrics": summarize(prep, held, prep["clips"]), "fold_rules": folds,
            "folds_agree": folds[0] == folds[1], "final_rule": list(rules[j]),
            "final_in_sample": summarize(prep, all_stats[j], prep["clips"])}


def evaluate_fixed(prep: dict, score: np.ndarray, rule) -> dict:
    st = rule_stats(prep, score, rule)
    return {"held": st, "metrics": summarize(prep, st, prep["clips"]), "rule": list(rule)}


# ------------------------------------------------------------------ bootstrap over clips (paired)
def bootstrap(prep: dict, helds: dict[str, dict], n: int = 1000, seed: int = 0) -> dict[str, np.ndarray]:
    """(n, 2) arrays [event F1, rate MAE] per method, the same resampled clips for every method."""
    clips = prep["clips"]
    rng = np.random.default_rng(seed)
    tracks_by_clip: dict[str, list] = {}
    for k, mins in prep["minutes"].items():
        if mins * 60 >= MIN_SEC:
            tracks_by_clip.setdefault(k[0], []).append(k)
    out = {name: np.zeros((n, 2)) for name in helds}
    for b in range(n):
        pick = rng.choice(len(clips), len(clips), replace=True)
        for name, h in helds.items():
            tp = fp = fn = 0
            errs = []
            for i in pick:
                c = clips[i]
                v = h["clip"].get(c)
                if v is not None:
                    tp, fp, fn = tp + v[0], fp + v[1], fn + v[2]
                for k in tracks_by_clip.get(c, []):
                    errs.append(abs(h["pred_n"].get(k, 0) - prep["true_n"][k]) / prep["minutes"][k])
            out[name][b] = (m.precision_recall_f1(tp, fp, fn)[2], np.mean(errs) if errs else np.nan)
    return out


def ci(x: np.ndarray) -> list[float]:
    x = x[np.isfinite(x)]
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))] if len(x) else [float("nan")] * 2


# ------------------------------------------------------------------ scores of each model on the val rows
def scores_for(kind: str, path: str | None, va: dict, dev: str) -> np.ndarray:
    if kind == "blendshape":
        return bv.score_blendshape(va)
    if kind == "cnn":
        return bv.cnn_scorer(Path(path), dev)(va)
    import torch

    if kind == "teacher2":
        from ml.blink import score_rldd as sr
        from ml.blink import teacher2 as t2

        net = t2.build_model(pretrained=False).to(dev)
        net.load_state_dict(sr.load_ckpt(Path(path), dev)["state_dict"])
        return t2.predict(net, va, dev)
    if kind == "teacher3":
        from ml.blink import score_rldd as sr

        c = sr.load_ckpt(Path(path), dev)
        net = t3.build_model(len(c["features"])).to(dev)
        net.load_state_dict(c["state_dict"])
        return t3.predict(net, t3.normalise(t3.raw_features(va), np.asarray(c["mu"], np.float32), np.asarray(c["sd"], np.float32)), va, dev)
    if kind == "student":
        from ml.blink import student_v2 as s2

        ck = torch.load(path, map_location="cpu", weights_only=False)
        spec = ck["spec"]
        net = s2.build_model(ck.get("size") or spec.get("size", "small"), pretrained=False)
        net.load_state_dict(ck["state_dict"])
        st = spec["inputs"]["feats"]["standardise"]
        mu, sd = np.asarray(st["mean"], np.float32), np.asarray(st["std"], np.float32)
        X = np.nan_to_num((s2.causal_features(va) - mu) / sd, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        return s2.predict(net.to(dev), va, X, dev)
    if kind == "scores":
        with np.load(path) as z:
            same = (np.array_equal(z["clip"].astype(str), np.asarray(va["clip"]).astype(str))
                    and np.array_equal(z["person"], va["person"]) and np.array_equal(z["frame"], va["frame"]))
            if not same:
                raise SystemExit(f"{path}: rows do not match the evaluation rows (with --extra, use the student checkpoint "
                                 "instead of a val_scores file)")
            return z["score"].astype(np.float64)
    raise SystemExit(f"unknown model kind {kind!r}")


def parse_model(spec: str) -> tuple[str, str, str | None]:
    name, _, rest = spec.partition("=")
    kind, _, path = rest.partition(":")
    if path:
        if kind != "scores" and not Path(path).resolve().is_relative_to((ROOT / "ml" / "checkpoints").resolve()) and \
                kind in ("cnn", "teacher2", "teacher3", "student"):
            raise SystemExit(f"{name}: checkpoints are read from ml/checkpoints only ({path})")
        if not Path(path).exists():
            raise SystemExit(f"{name}: {path} not found")
    return name, kind, path or None


def fmt(x, nd=3):
    return "-" if x is None or not np.isfinite(x) else f"{x:.{nd}f}"


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mpeblink", type=Path, required=True)
    ap.add_argument("--model", action="append", default=[], help="name=kind[:path]; kinds blendshape, cnn, teacher2, "
                                                                 "teacher3, student, scores (repeatable)")
    ap.add_argument("--v2", default=None, help="name of the v2 model for approved_for_main")
    ap.add_argument("--extra", action="append", default=[],
                    help="decision data next to MPEblink val: name=processed root (its val/ split), e.g. "
                         "eyeblink8=ml/data/processed/eyeblink8; the rule is chosen on all of them together")
    ap.add_argument("--run-id", default="counting-001")
    ap.add_argument("--fps-sim", type=float, default=15.0, help="12 = simulate a 12 fps phone camera (drop every 5th frame); "
                                                               "minutes and every frame-based parameter as the phone would use them")
    ap.add_argument("--rules-from", type=Path, default=None,
                    help="no tuning: apply each model's final_rule from this counting run json (the rules frozen for the phone)")
    ap.add_argument("--family", choices=("peak", "hyst", "both"), default="peak", help="rule family to tune (Manager: peak)")
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--max-clips", type=int, default=None, help="smoke runs only")
    ap.add_argument("--commit", default="uncommitted")
    ap.add_argument("--split", choices=("val", "test"), default="val")
    ap.add_argument("--allow-test", action="store_true", help="MPEblink test: the single final run (Review gate); "
                                                              "needs --rules-from, no --extra, no tuning")
    ap.add_argument("--head-gate", type=float, default=None,
                    help="keep only rows with head angle arccos(cos pitch cos yaw) <= this (deg), the phone's QualityGuard "
                         "head_angle rule; rows without pitch/yaw are kept. Report both: all rows and gated rows")
    a = ap.parse_args(argv)
    if a.split == "test" and not (a.allow_test and a.rules_from and not a.extra):
        raise SystemExit("test split: needs --allow-test and --rules-from (frozen rules), and no --extra")
    from ml.blink import teacher2 as t2

    dev = t2.device()
    va = t3.load_features(a.mpeblink, a.split, with_crops=True, max_clips=a.max_clips, allow_test=a.split == "test")
    sets = {f"mpeblink_{a.split}": set(np.asarray(va["clip"]).astype(str).tolist())}
    for spec in a.extra:
        ename, _, root = spec.partition("=")
        ex = t3.load_features(Path(root), "val", with_crops=True, max_clips=a.max_clips)
        ex["clip"] = np.char.add(f"{ename}/", np.asarray(ex["clip"]).astype(str))
        sets[ename] = set(ex["clip"].tolist())
        keys = [k for k in va if k in ex]
        va = {k: np.concatenate([np.asarray(va[k]), np.asarray(ex[k])]) for k in keys}
        print(f"{ename}: {len(ex['blink']):,} rows, {len(sets[ename])} videos added (decision data)", flush=True)
    if a.fps_sim != FPS:
        n0 = len(va["blink"])
        va = thin_to_fps(va, a.fps_sim)
        print(f"simulated {a.fps_sim:g} fps: {len(va['blink']):,} of {n0:,} rows kept", flush=True)
    va_all, keep = va, None  # models score ALL rows (as on the phone); the gate only removes rows from counting + metrics
    if a.head_gate is not None:
        p, y = np.radians(np.asarray(va["pitch"], float)), np.radians(np.asarray(va["yaw"], float))
        ang = np.degrees(np.arccos(np.clip(np.cos(p) * np.cos(y), -1, 1)))
        keep = ~(ang > a.head_gate)  # NaN angle kept
        va = {k: np.asarray(v)[keep] for k, v in va.items()}
        print(f"head gate {a.head_gate:g} deg: {keep.sum():,} of {len(keep):,} rows kept ({100 * keep.mean():.1f} %); "
              f"a removed row breaks the run", flush=True)
    prep = prepare(va, a.fps_sim)
    frozen = json.loads(a.rules_from.read_text())["results"] if a.rules_from else None
    print(f"MPEblink {a.split}: {len(va['blink']):,} rows, {len(prep['clips'])} clips, "
          f"{sum(len(t) for t in prep['true'])} true blinks", flush=True)

    res, helds = {}, {}
    for spec in a.model:
        name, kind, path = parse_model(spec)
        print(f"{name}: scoring val ...", flush=True)
        s = np.asarray(scores_for(kind, path, va_all, dev), np.float64)
        if keep is not None:
            s = s[keep]
        s[~np.isfinite(s)] = np.nan  # a missing score never counts as closed (NaN >= thr is False)
        fin = np.isfinite(s)
        frame_ap = m.average_precision(np.asarray(va["blink"])[fin].astype(int), s[fin]) if fin.any() else float("nan")
        if frozen is not None:
            rule = tuple(frozen[name]["final_rule"])
            r = evaluate_fixed(prep, s, rule)
            res[name] = {"kind": kind, "path": path, "frozen_rule": list(rule), "metrics": r["metrics"],
                         "frame_pr_auc_secondary": frame_ap}
            helds[f"{name} (rule tuned)"] = r["held"]  # label kept: the frozen rule is the one tuned in --rules-from
            print(f"{name}: frozen rule {list(rule)}, {r['metrics']}", flush=True)
        else:
            print(f"{name}: searching the counting rule ...", flush=True)
            r = evaluate_tuned(prep, s, grid("peak") + grid("hyst") if a.family == "both" else grid(a.family))
            res[name] = {"kind": kind, "path": path, **{k: v for k, v in r.items() if k != "held"}}
            helds[f"{name} (rule tuned)"] = r["held"]
            print(f"{name}: tuned rule folds {r['fold_rules']}, final {r['final_rule']}, {r['metrics']}", flush=True)
        if name in APP_RULES:
            f = evaluate_fixed(prep, s, APP_RULES[name])
            res[name]["app_rule"] = {"rule": f["rule"], "metrics": f["metrics"]}
            helds[f"{name} (app rule)"] = f["held"]
            print(f"{name}: app rule {f['rule']}, {f['metrics']}", flush=True)

    boot = bootstrap(prep, helds, a.bootstrap) if a.bootstrap > 0 and helds else {}
    rows = []
    for label, h in helds.items():
        mt = summarize(prep, h, prep["clips"])
        b = boot.get(label)
        rows.append((label, mt, ci(b[:, 0]) if b is not None else None, ci(b[:, 1]) if b is not None else None))
    how = f"rules FROZEN from {a.rules_from.name}" if frozen is not None else "counting rule 2-fold by clip"
    lines = [f"### {a.run_id}: {' + '.join(sets)} at {a.fps_sim:g} fps ({len(va['blink']):,} rows), {how} "
             f"(app rules fixed), per-blink overlap rule, 95 % CI over clips",
             "", "| method | recall | precision | event F1 [CI] | F1 IoU>=0.5 | rate MAE /min [CI] | tracks |",
             "|---|---|---|---|---|---|---|"]
    for label, mt, cf, cm in rows:
        f1s = fmt(mt["event_f1"]) + (f" [{fmt(cf[0])}, {fmt(cf[1])}]" if cf else "")
        maes = fmt(mt["rate_mae"], 2) + (f" [{fmt(cm[0], 2)}, {fmt(cm[1], 2)}]" if cm else "")
        lines.append(f"| {label} | {fmt(mt['recall'])} | {fmt(mt['precision'])} | {f1s} | {fmt(mt['event_f1_iou50'])} | {maes} | {mt['tracks']} |")

    approved = None
    if a.v2:
        v2 = f"{a.v2} (rule tuned)"
        if v2 not in helds or not all(f"{b} (app rule)" in helds for b in APP_RULES):
            raise SystemExit("approved_for_main needs --v2 and both app-rule baselines (blendshape, k9) as --model")
        mv = summarize(prep, helds[v2], prep["clips"])
        checks, diffs = {}, {}
        for bname in APP_RULES:
            mb = summarize(prep, helds[f"{bname} (app rule)"], prep["clips"])
            checks[bname] = {"event_f1": mv["event_f1"] > mb["event_f1"], "rate_mae": mv["rate_mae"] < mb["rate_mae"]}
            if boot:
                d = boot[v2] - boot[f"{bname} (app rule)"]
                diffs[bname] = {"event_f1_diff_ci": ci(d[:, 0]), "rate_mae_diff_ci": ci(d[:, 1])}
        approved = all(all(c.values()) for c in checks.values())
        lines += ["", f"approved_for_main = **{str(approved).lower()}** (v2 = {a.v2}; must beat both app-rule baselines on "
                      f"both metrics): {checks}", f"paired 95 % CI of v2 minus baseline: {diffs}"]
        res["approved_for_main"] = {"value": approved, "v2": a.v2, "checks": checks, "paired_diff_ci": diffs}
    if len(sets) > 1:
        lines += ["", "Per dataset (same held-out rules):", "", "| method | dataset | recall | precision | event F1 | rate MAE /min | tracks |",
                  "|---|---|---|---|---|---|---|"]
        for label, h in helds.items():
            for dname, dclips in sets.items():
                mt = summarize(prep, h, dclips)
                lines.append(f"| {label} | {dname} | {fmt(mt['recall'])} | {fmt(mt['precision'])} | {fmt(mt['event_f1'])} | "
                             f"{fmt(mt['rate_mae'], 2)} | {mt['tracks']} |")
    table = "\n".join(lines)
    print("\n" + table)
    if frozen is not None:
        lines += ["", "Frame PR-AUC (secondary): " + ", ".join(f"{k} {fmt(v.get('frame_pr_auc_secondary'))}"
                                                           for k, v in res.items() if isinstance(v, dict) and "kind" in v)]
        table = "\n".join(lines)
        print(lines[-1])
    out = {"run_id": a.run_id, "commit": a.commit, "split": a.split, "head_gate": a.head_gate, "rows": len(va["blink"]), "clips": len(prep["clips"]),
           "datasets": {k: len(v) for k, v in sets.items()}, "fps_sim": a.fps_sim,
           "rules_from": str(a.rules_from) if a.rules_from else None,
           "selection": f"max event F1, then min rate MAE within {TIE_F1}", "family": a.family, "results": res,
           "table": table, "ci": {k: {"event_f1": ci(v[:, 0]), "rate_mae": ci(v[:, 1])} for k, v in boot.items()}}
    runs = ROOT / "ml" / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    (runs / f"{a.run_id}.json").write_text(json.dumps(out, indent=1, default=float))
    return out


if __name__ == "__main__":
    main()
