"""RLDD pseudo-labels for the blink v2 student, with the reading-filter check (AI plan, decision 2026-12-11).

Part A — DEV_read (session 2026-12-11, person A1, run R1; app log, no crops): is the reading filter worth it?
  * truth from taps: a frame is "near a blink" if it lies in [tap - 0.8 s, tap + 0.2 s] after the run's best tap
    shift (same matching as session_eval_20261211); "no blink" if it is > 1.0 s away from every tap.
  * blendshape stand-in for the teachers: closed = mean(blinkL, blinkR) >= 0.5.
    TP frames = closed and near a blink; FP frames = closed and no blink.
  * looking-down zone, per person: (look_down - median) > k * MAD  or  (iris_v - median) > k * MAD, using the mean of
    both eyes, median/MAD over the person's face frames (MAD scaled by 1.4826). k is the smallest value in K_GRID
    with <= 10 % of TP frames inside the zone (fixed before looking at the result).
  * premise: FP frames are >= 2x more often in the zone than all no-blink frames AND >= 2x more often than TP frames
    (else the filter drops real blinks), with >= 20 FP frames.
Part B — on RLDD: blinkcnn (operating point 0.53) agreement with the calibrated teachers 2 and 3.
Part C — pseudo-labels on RLDD, two variants (both written):
  ours    1 if q2 >= 0.8 and q3 >= 0.8; 0 if q2 <= 0.2 and q3 <= 0.2; else 255 (ignored). q = calibrated probability.
  hybrid  blinkcnn (p >= 0.53) as a third vote: 1 if q2 >= 0.8 and q3 >= 0.8, or one of them >= 0.8, the other >= 0.5
          and blinkcnn says blink; 0 if q2 <= 0.2, q3 <= 0.2 and blinkcnn says open; else 255. If the reading filter
          is kept, a 1 inside the person's looking-down zone needs all three (q2 >= 0.8, q3 >= 0.8, blinkcnn).
  The filter (hybrid only; "ours" stays teachers 2+3 only) is kept only if the premise holds, a k exists, and it
  changes >= 1 % of the hybrid pseudo-blink events.
Writes ml/data/processed/rldd_v2/pseudo/{ours,hybrid}/<clip>.npz (slot, person, label, soft = mean(q2, q3)) and
ml/runs/pseudo-001.json. Nothing is tuned on children's runs; test splits are not read.

    python -u -m ml.blink.pseudo_labels --session ml/data/raw/session_2026-12-11
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ml.blink import calibrate_teachers as ct
from ml.blink import session_eval_20261211 as se
from ml.blink.a36_eval import read_csv
from ml.common import metrics as m

ROOT = Path(__file__).resolve().parents[2]
K_GRID = (1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0)
BCNN_T = 0.53  # blinkcnn's published operating point (registry), not fitted by us
HI, LO = 0.8, 0.2


# ------------------------------------------------------------------ zone (shared by DEV_read and RLDD)
def robust(x: np.ndarray) -> tuple[float, float]:
    x = x[np.isfinite(x)]
    if not len(x):
        return np.nan, np.nan
    med = float(np.median(x))
    return med, float(1.4826 * np.median(np.abs(x - med))) or 1e-6


def zone(look_down: np.ndarray, iris_v: np.ndarray, k: float) -> np.ndarray:
    """True where the frame looks down compared with this person's own median (arrays = one person)."""
    (m1, s1), (m2, s2) = robust(look_down), robust(iris_v)
    with np.errstate(invalid="ignore"):
        return ((look_down - m1) > k * s1) | ((iris_v - m2) > k * s2)


# ------------------------------------------------------------------ part A: DEV_read
def dev_read(session: Path, person: str = "A1", run_name: str = "R1") -> dict:
    logs = session / "phone_logs" / "signal_log"
    raw = [r for p in sorted(logs.glob("frames_*.csv")) for r in read_csv(p)]
    seconds = [r for p in sorted(logs.glob("seconds_*.csv")) for r in read_csv(p)]
    frames = se.with_wall(raw, seconds)
    runs = [r for p, r in se.read_runs(read_csv(session / "taps_clean.csv")) if p == person and r.name == run_name]
    if len(runs) != 1:
        raise SystemExit(f"expected one {person} {run_name} run in taps_clean.csv, found {len(runs)}")
    run = runs[0]
    f = [r for r in se.inside(frames, run.start, run.stop) if r["face"] == "1" and r.get("look_down_left")]
    phone = sorted(r["wall"] for r in se.inside(frames, run.start, run.stop) if r["blink"] == "1")
    shift, _ = se.best_shift(phone, run.taps)
    taps = np.array([t + shift for t in run.taps])
    wall = np.array([r["wall"] for r in f])
    num = lambda k: np.array([float(r[k]) if r.get(k) not in (None, "") else np.nan for r in f])  # noqa: E731
    ld = (num("look_down_left") + num("look_down_right")) / 2
    iv = (num("iris_v_left") + num("iris_v_right")) / 2
    closed = (num("blinkL") + num("blinkR")) / 2 >= 0.5
    d = taps[None, :] - wall[:, None]  # tap minus frame
    near = np.any((d >= -0.2) & (d <= 0.8), axis=1)
    far = np.all(np.abs(d) > 1.0, axis=1)
    tp, fp = closed & near, closed & far
    out = {"frames": int(len(f)), "taps": int(len(taps)), "tap_shift_s": shift, "tp_frames": int(tp.sum()),
           "fp_frames": int(fp.sum()), "no_blink_frames": int(far.sum())}
    k_ok = None
    for k in K_GRID:
        z = zone(ld, iv, k)
        if tp.sum() and z[tp].mean() <= 0.10:
            k_ok = k
            break
    out["k"] = k_ok
    if k_ok is not None:
        z = zone(ld, iv, k_ok)
        base = float(z[far].mean()) if far.any() else np.nan
        fp_in = float(z[fp].mean()) if fp.any() else np.nan
        out.update({"tp_in_zone": round(float(z[tp].mean()), 3), "fp_in_zone": round(fp_in, 3),
                    "no_blink_in_zone": round(base, 3), "enrichment": round(fp_in / base, 2) if base else None})
    # the filter must hit false blinks clearly more often than true ones, else it removes real blinks
    sel = (out.get("fp_in_zone") or 0) >= 2.0 * max(out.get("tp_in_zone") or 0, 0.01)
    out["selectivity_ok"] = bool(sel)
    out["premise"] = bool(k_ok is not None and out["fp_frames"] >= 20 and (out.get("enrichment") or 0) >= 2.0 and sel)
    return out


# ------------------------------------------------------------------ RLDD helpers
def load_rldd(rldd: Path, name: str, cals: dict) -> dict:
    with np.load(rldd / "scores" / f"{name}.npz") as z:
        s = {k: z[k] for k in z.files}
    with np.load(rldd / "blinkcnn" / f"{name}.npz") as z:
        if not (np.array_equal(z["slot"], s["slot"]) and np.array_equal(z["person"], s["person"])):
            raise SystemExit(f"{name}: blinkcnn rows do not line up with the teacher scores")
        s["p_bcnn"] = z["p_bcnn"]
    s["q2"], s["q3"] = ct.apply_cal(cals["teacher2"], s["p_t2"]), ct.apply_cal(cals["teacher3"], s["p_t3"])
    return s


def events(binary: np.ndarray, slot: np.ndarray) -> list:
    return ct._events(binary.astype(np.int8), slot.astype(np.int64))


def labels(s: dict, k: float | None, use_filter: bool) -> dict[str, np.ndarray]:
    """ours: teachers 2+3 only. hybrid: blinkcnn as a third vote; with the filter, inside the person's looking-down
    zone a 1 needs all three teachers."""
    q2, q3, b = s["q2"], s["q3"], s["p_bcnn"] >= BCNN_T
    ours = np.full(len(q2), 255, np.uint8)
    ours[(q2 >= HI) & (q3 >= HI)] = 1
    ours[(q2 <= LO) & (q3 <= LO)] = 0
    hyb = np.full(len(q2), 255, np.uint8)
    one_hi = ((q2 >= HI) & (q3 >= 0.5)) | ((q3 >= HI) & (q2 >= 0.5))
    hyb[((q2 >= HI) & (q3 >= HI)) | (one_hi & b)] = 1
    hyb[(q2 <= LO) & (q3 <= LO) & ~b] = 0
    if use_filter and k is not None:
        all3 = (q2 >= HI) & (q3 >= HI) & b
        hyb[looking_down(s, k) & (hyb == 1) & ~all3] = 255
    return {"ours": ours, "hybrid": hyb}


def looking_down(s: dict, k: float) -> np.ndarray:
    z = np.zeros(len(s["slot"]), bool)
    for pid in np.unique(s["person"]):
        sel = s["person"] == pid
        z[sel] = zone(s["look_down"][sel], s["iris_v"][sel], k)
    return z


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--session", type=Path, default=ROOT / "ml" / "data" / "raw" / "session_2026-12-11")
    ap.add_argument("--rldd", type=Path, default=ROOT / "ml" / "data" / "processed" / "rldd_v2")
    ap.add_argument("--calibration", type=Path, default=ROOT / "ml" / "checkpoints" / "teacher_calibration.json")
    ap.add_argument("--commit", default="uncommitted")
    a = ap.parse_args(argv)
    cals = json.loads(a.calibration.read_text())

    dev = dev_read(a.session)
    print("DEV_read (A1 R1, blendshape stand-in):", dev, flush=True)

    names = sorted(p.stem for p in (a.rldd / "scores").glob("*.npz"))
    if len(names) != 36 or len(list((a.rldd / "blinkcnn").glob("*.npz"))) != 36:
        raise SystemExit("need 36 teacher score files and 36 blinkcnn files in ml/data/processed/rldd_v2")
    data = {n: load_rldd(a.rldd, n, cals) for n in names}

    # part B: blinkcnn vs teachers (frames and events)
    agree = {}
    for t in ("q2", "q3"):
        a1 = np.concatenate([d[t] >= 0.5 for d in data.values()])
        b1 = np.concatenate([d["p_bcnn"] >= BCNN_T for d in data.values()])
        po = np.mean(a1 == b1)
        pe = a1.mean() * b1.mean() + (1 - a1.mean()) * (1 - b1.mean())
        tp = fp = fn = 0
        for d in data.values():
            for pid in np.unique(d["person"]):
                sel = d["person"] == pid
                e = m.event_overlap_metrics(events(d[t][sel] >= 0.5, d["slot"][sel]), events(d["p_bcnn"][sel] >= BCNN_T, d["slot"][sel]))
                tp, fp, fn = tp + e["tp"], fp + e["fp"], fn + e["fn"]
        agree[f"bcnn_vs_{'teacher2' if t == 'q2' else 'teacher3'}"] = {
            "bcnn_blink_%": round(100 * float(b1.mean()), 2), "kappa": round(float((po - pe) / (1 - pe)), 3),
            "event_f1": round(m.precision_recall_f1(int(tp), int(fp), int(fn))[2], 3)}
    print("blinkcnn agreement:", agree, flush=True)

    # part C: does the filter change anything? (hybrid, with vs without the zone rule)
    def count(use_filter):
        n_ev = 0
        lab = {n: labels(d, dev["k"], use_filter) for n, d in data.items()}
        for n, d in data.items():
            for pid in np.unique(d["person"]):
                sel = d["person"] == pid
                n_ev += len(events(lab[n]["hybrid"][sel] == 1, d["slot"][sel]))
        return n_ev, lab

    ev_off, lab_off = count(False)
    changed = 0
    if dev["k"] is not None:
        for n, d in data.items():
            lost = (lab_off[n]["hybrid"] == 1) & looking_down(d, dev["k"]) & ~((d["q2"] >= HI) & (d["q3"] >= HI) & (d["p_bcnn"] >= BCNN_T))
            for pid in np.unique(d["person"]):
                sel = d["person"] == pid
                changed += len(events(lost[sel], d["slot"][sel]))
    change_pct = 100 * changed / max(ev_off, 1)
    keep = bool(dev["premise"] and dev["k"] is not None and change_pct >= 1.0)
    final = {n: labels(d, dev["k"], keep) for n, d in data.items()} if keep else lab_off
    print(f"reading filter: premise {dev['premise']}, k {dev['k']}, changes {change_pct:.2f} % of hybrid pseudo-blink "
          f"events -> {'KEPT' if keep else 'DROPPED'}", flush=True)

    summary = {}
    for variant in ("ours", "hybrid"):
        out_dir = a.rldd / "pseudo" / variant
        out_dir.mkdir(parents=True, exist_ok=True)
        lab_all = np.concatenate([final[n][variant] for n in names])
        for n, d in data.items():
            np.savez_compressed(out_dir / f"{n}.npz", slot=d["slot"], person=d["person"], label=final[n][variant],
                                soft=((d["q2"] + d["q3"]) / 2).astype(np.float32))
        summary[variant] = {"rows": int(len(lab_all)), "labelled_%": round(100 * float(np.mean(lab_all != 255)), 2),
                            "blink_%_of_labelled": round(100 * float(np.mean(lab_all[lab_all != 255] == 1)), 2)}
    print("pseudo-labels:", summary, flush=True)

    out = {"run_id": "pseudo-001", "commit": a.commit, "dev_read": dev, "blinkcnn_agreement": agree,
           "filter": {"kept": keep, "k": dev["k"], "changed_events_%": round(change_pct, 2)}, "pseudo": summary}
    runs = ROOT / "ml" / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    (runs / "pseudo-001.json").write_text(json.dumps(out, indent=1, default=float))
    return out


if __name__ == "__main__":
    main()
