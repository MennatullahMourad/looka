"""Export a blink v2 student (ml/blink/student_v2.py) for the phone: two .tflite files + blink_v2.json + parity fixture.

Why two files: the full student re-runs the eye CNN on all 32 x 2 crops of the window for every new frame
(~0.6 G multiply-adds). Split, the eye model runs ONCE per frame on its 2 crops and the phone keeps the last 32
eye embeddings in a ring buffer; the temporal model then only sees embeddings + numbers. Same maths, ~32x less work.
  blink_v2_eye.tflite       in  crops  float32 [1, 2, 36, 60]  (left, right) gray 0..255 / 255      out emb [1, E]
  blink_v2_temporal.tflite  in  emb    float32 [1, 32, E]      (oldest .. newest frame)
                                feats  float32 [1, 32, 12]     standardised (mean / std in the json), NaN -> 0
                                avail  float32 [1, 32, 2]      [crops present, features present]
                            out prob   float32 [1]             blink probability of window frame 29 (= newest - 2)
Checks (on the export machine, e.g. Colab): full PyTorch model vs split PyTorch vs split .tflite on random inputs and
on real MPEblink VAL windows (max |difference| must be <= 1e-4); file sizes; rough host-CPU time (not the phone).
Writes, into --out:
  blink_v2_eye.tflite, blink_v2_temporal.tflite
  blink_v2.json           inputs, feature recipe + mean / std, window rules, counting rule, approved_for_main, checks
  blink_v2_parity.json    SYNTHETIC only (FOUNDATIONS: no face images or research data in git): 3 windows of made-up
                          eye crops + numbers with the expected embedding and probability of THIS model, and a 300-frame
                          made-up feature sequence (7 raw numbers per frame, with a NaN and a face-loss gap -> expected
                          12 standardised features). The real-data parity check is only reported (numbers) in blink_v2.json.
Test data is never read (teacher3.load_features refuses it).

    python -m ml.blink.export_student_v2 --checkpoint ml/checkpoints/student-v2-base-soft-001.pt \\
        --counting-json ml/runs/counting-002.json --model base_soft --mpeblink <processed>/mpeblink --out <dir>
"""
from __future__ import annotations

import argparse
import base64
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from ml.blink import student_v2 as s2
from ml.blink import teacher3 as t3

TOL = 1e-4


class EyeEncoder(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.eye = net.eye
        self.E = net.E

    def forward(self, crops):  # (1, 2, 36, 60) -> (1, E)
        return self.eye(crops.reshape(2, 1, 36, 60)).reshape(1, self.E)


class TemporalHead(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, emb, feats, avail):  # (1, T, E), (1, T, 12), (1, T, 2) -> (1,)
        return torch.sigmoid(self.net.temporal(emb, feats, avail))


def load(ckpt: Path):
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    spec = ck["spec"]
    net = s2.build_model(ck.get("size") or spec.get("size", "small"), pretrained=False)
    net.load_state_dict(ck["state_dict"])
    st = spec["inputs"]["feats"]["standardise"]
    return net.eval(), ck, spec, np.asarray(st["mean"], np.float32), np.asarray(st["std"], np.float32)


def std_features(rows, mu, sd) -> np.ndarray:
    return np.nan_to_num((s2.causal_features(rows) - mu) / sd, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def real_windows(rows, X, n: int, seed: int = 0):
    """n val windows (half centred on blink frames): crops uint8 (n, T, 2, 36, 60), feats (n, T, 12)."""
    rng = np.random.default_rng(seed)
    lo, hi = s2.window_index(rows)
    y = rows["blink"].astype(int)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    i = np.r_[rng.choice(pos, min(n // 2, len(pos)), replace=False), rng.choice(neg, n - min(n // 2, len(pos)), replace=False)]
    w = s2.windows(i, lo, hi)
    crops = np.stack([rows["left60"], rows["right60"]], 1)[w]
    return crops, X[w]


def synthetic_crops(rng, n_frames: int) -> np.ndarray:
    """Made-up eye-like uint8 crops (n_frames, 2, 36, 60): gradient + dark ellipse ('iris') + noise. No real person."""
    yy, xx = np.mgrid[0:36, 0:60]
    out = np.zeros((n_frames, 2, 36, 60), np.uint8)
    for t in range(n_frames):
        for e in range(2):
            open_ = 1.0 if (t % 11) > 2 else 0.2
            cx, cy = 30 + rng.normal(0, 1.5), 18 + rng.normal(0, 1)
            img = 140 + 40 * (xx / 60.0) + rng.normal(0, 6, (36, 60))
            img[((xx - cx) / 8) ** 2 + ((yy - cy) / (7 * open_ + 0.5)) ** 2 < 1] -= 90
            out[t, e] = np.clip(img, 0, 255).astype(np.uint8)
    return out


def synthetic_feature_rows(rng, n: int = 300) -> dict:
    """Made-up raw MediaPipe numbers for one person: blinks every ~50 frames, one NaN iris value, a 10-frame
    face-loss gap at frames 150-159 (missing rows -> the feature median restarts after it)."""
    frames = np.r_[np.arange(0, 150), np.arange(160, n)]
    m = len(frames)
    blink = np.zeros(m)
    blink[(frames % 50) < 3] = 1
    rows = {"clip": np.array(["synthetic"] * m), "person": np.zeros(m, int), "frame": frames, "blink": blink.astype(np.uint8),
            "ear_left": 0.30 - 0.22 * blink + rng.normal(0, 0.01, m), "ear_right": 0.29 - 0.21 * blink + rng.normal(0, 0.01, m),
            "bs_left": 0.08 + 0.75 * blink + rng.normal(0, 0.02, m), "bs_right": 0.09 + 0.74 * blink + rng.normal(0, 0.02, m),
            "pitch": -5 + rng.normal(0, 2, m), "yaw": 10 + rng.normal(0, 3, m), "iris_px": 12 + rng.normal(0, 0.3, m)}
    rows["iris_px"][40] = np.nan
    return {k: (np.asarray(v, np.float32).astype(np.float64) if k in t3.RAW else v) for k, v in rows.items()}


def tflite_fn(path: Path):
    try:
        from ai_edge_litert.interpreter import Interpreter
    except ImportError:
        from tensorflow.lite.python.interpreter import Interpreter  # type: ignore
    it = Interpreter(model_path=str(path))
    it.allocate_tensors()
    ins, out = it.get_input_details(), it.get_output_details()[0]

    def run(*arrays):
        for d, a in zip(ins, arrays):
            it.set_tensor(d["index"], np.ascontiguousarray(a, np.float32))
        it.invoke()
        return np.array(it.get_tensor(out["index"]))

    return run, [(d["name"], d["shape"].tolist()) for d in ins]


def pipeline(eye_run, temp_run, crops01, feats, avail):
    """Phone-style: eye model per frame, then the temporal model on the 32 embeddings. crops01: (T, 2, 36, 60)."""
    emb = np.concatenate([eye_run(crops01[t][None]) for t in range(len(crops01))])[None]
    return float(temp_run(emb, feats[None], avail[None]).reshape(-1)[0]), emb[0]


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--counting-json", type=Path, required=True, help="counting_eval run with the final rule + approved_for_main")
    ap.add_argument("--model", default="base_soft", help="name of this model in the counting json")
    ap.add_argument("--mpeblink", type=Path, required=True, help="processed MPEblink root (val/ is read, never test)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-check", type=int, default=64)
    ap.add_argument("--max-clips", type=int, default=12)
    ap.add_argument("--commit", default="uncommitted")
    a = ap.parse_args(argv)
    try:
        import litert_torch as conv
    except ImportError:
        import ai_edge_torch as conv  # type: ignore

    net, ck, spec, mu, sd = load(a.checkpoint)
    cj = json.loads(a.counting_json.read_text())
    res = cj["results"][a.model]
    rule = res["final_rule"]
    if rule[0] != "peak":
        raise SystemExit(f"final rule {rule} is not the 'peak' family the phone implements")
    approved = cj.get("approved_for_main") or cj.get("results", {}).get("approved_for_main") or {}  # counting_eval keeps it in results
    if not approved:
        raise SystemExit(f"{a.counting_json} has no approved_for_main (run counting_eval with --v2 {a.model})")
    if approved.get("v2") not in (None, a.model):
        raise SystemExit(f"approved_for_main in {a.counting_json} is for {approved.get('v2')}, not {a.model}")
    a.out.mkdir(parents=True, exist_ok=True)
    eye, temp = EyeEncoder(net).eval(), TemporalHead(net).eval()
    T, E = s2.T, net.E
    conv.convert(eye, (torch.rand(1, 2, 36, 60),)).export(str(a.out / "blink_v2_eye.tflite"))
    conv.convert(temp, (torch.randn(1, T, E), torch.randn(1, T, 12), torch.ones(1, T, 2))).export(str(a.out / "blink_v2_temporal.tflite"))
    eye_run, eye_in = tflite_fn(a.out / "blink_v2_eye.tflite")
    temp_run, temp_in = tflite_fn(a.out / "blink_v2_temporal.tflite")

    va = t3.load_features(a.mpeblink, "val", with_crops=True, max_clips=a.max_clips)
    X = std_features(va, mu, sd)
    crops_u8, feats = real_windows(va, X, a.n_check)
    rng = np.random.default_rng(1)
    checks = {"full_vs_split_torch": 0.0, "split_torch_vs_tflite_real": 0.0, "random_tflite": 0.0}
    with torch.no_grad():
        for k in range(len(crops_u8)):
            c01 = crops_u8[k].astype(np.float32) / 255.0
            av = np.ones((T, 2), np.float32)
            full = float(net(torch.from_numpy(c01[None]), torch.from_numpy(feats[k][None]), torch.from_numpy(av[None])))
            emb_t = torch.cat([eye(torch.from_numpy(c01[t][None])) for t in range(T)])[None]
            split = float(temp(emb_t, torch.from_numpy(feats[k][None]), torch.from_numpy(av[None])))
            tfl, _ = pipeline(eye_run, temp_run, c01, feats[k], av)
            checks["full_vs_split_torch"] = max(checks["full_vs_split_torch"], abs(full - split))
            checks["split_torch_vs_tflite_real"] = max(checks["split_torch_vs_tflite_real"], abs(split - tfl))
        for _ in range(16):
            c01 = rng.random((T, 2, 36, 60), dtype=np.float32)
            f = rng.normal(size=(T, 12)).astype(np.float32)
            av = (rng.random((T, 2)) > 0.2).astype(np.float32)
            ref = float(net(torch.from_numpy(c01[None]), torch.from_numpy(f[None]), torch.from_numpy(av[None])))
            tfl, _ = pipeline(eye_run, temp_run, c01, f, av)
            checks["random_tflite"] = max(checks["random_tflite"], abs(ref - tfl))
    ok = all(v <= TOL for v in checks.values())

    one = rng.random((1, 2, 36, 60), dtype=np.float32)
    for _ in range(5):  # warm-up
        eye_run(one)
    t_eye, t_tmp = [], []
    for _ in range(100):
        t0 = time.perf_counter()
        eye_run(one)
        t_eye.append((time.perf_counter() - t0) * 1000)
        t0 = time.perf_counter()
        temp_run(np.zeros((1, T, E), np.float32), np.zeros((1, T, 12), np.float32), np.ones((1, T, 2), np.float32))
        t_tmp.append((time.perf_counter() - t0) * 1000)

    sizes = {f: round((a.out / f).stat().st_size / 1e6, 3) for f in ("blink_v2_eye.tflite", "blink_v2_temporal.tflite")}
    _, thr, w, refractory, min_len = rule
    m = res["metrics"]
    meta = {
        "model": "blink_v2", "checkpoint": a.checkpoint.name, "size": ck.get("size") or spec.get("size"), "commit": a.commit,
        "counting_run": cj.get("run_id"), "files": sizes, "fps": 15, "frames_per_window": T, "lookahead_frames": s2.LOOKAHEAD,
        "predicts_frame_index_in_window": s2.TARGET, "causal": True,
        "eye_model": {"file": "blink_v2_eye.tflite", "inputs": eye_in, "input": "crops [1, 2, 36, 60] float32 = gray 0..255 / 255, "
                      "[left (subject's), right]; recipe ml/scripts/eye_crop.py (parity: EyeCropGoldenTest)",
                      "output": f"embedding [1, {E}] float32; run once per frame, keep the last {T} in a ring buffer"},
        "temporal_model": {"file": "blink_v2_temporal.tflite", "inputs": temp_in,
                           "emb": f"[1, {T}, {E}] embeddings of the window, oldest first",
                           "feats": {"shape": [1, T, 12], "order": s2.FEATURES, "raw_transform": "pitch / 30, yaw / 30, iris_px -> natural log",
                                     "rel": f"value - running median of the last {s2.W_MED} frames of the same UNBROKEN run (past + current, "
                                            "NaN ignored); the history RESTARTS after any frame without a face (as in training)",
                                     "standardise": {"mean": [float(v) for v in mu], "std": [float(v) for v in sd]},
                                     "missing": "NaN -> 0 after standardising"},
                           "avail": "[1, 32, 2] per FRAME (not per eye): [both eye crops present, the 12 features present]. "
                                    "Training only had frames with a face and both crops, and dropped a whole modality per window "
                                    "at random; on the phone send [1, 1] for every frame of a run (a frame without a face or "
                                    "a crop is not sent: it breaks the run, see run_breaks)",
                           "output": f"blink probability of window frame {s2.TARGET} (the newest frame minus {s2.LOOKAHEAD})"},
        "run_breaks": "a run = consecutive frames that each have a face and both eye crops (training kept only such frames). "
                      "Any other frame ends the run: the 32-frame window and the 450-frame feature median restart after it",
        "warm_up": "the temporal model runs from the FIRST frame of a run, no zero filling: window slots older than the run's "
                   "first frame get that first frame again (its embedding, features and avail), exactly as in training "
                   "(student_v2.windows clips to the run). The probability for frame i comes out when frame i + 2 arrives; "
                   "the first output of a run is for its frame 0, when its frame 2 arrives. When a run ends, training pads "
                   "the newest side with the run's last frame, so the last 2 frames can still be scored that way (recommended) "
                   "or skipped",
        "raw_inputs": {"order": list(t3.RAW), "fixture": "blink_v2_landmarks_fixture.json (landmarks in image pixels -> the 7 "
                       "raw numbers; EAR / iris indices and formulas inside)",
                       "iris_px_note": "pixels of the image MediaPipe analysed: depends on that image size; training videos "
                                       "were mostly 480p-1080p, so send MediaPipe an image of that order"},
        "counting_rule": {"family": "peak", "fps": 15, "lookahead_frames": s2.LOOKAHEAD, "threshold": float(thr), "smooth_frames": int(w),
                          "baseline_window_frames": 900, "refractory_frames": int(refractory), "min_run_frames": int(min_len),
                          "max_run_frames": 15, "fixture": "blink_v2_counting_fixture.json (ml/blink/blink_v2_fixtures.py)",
                          "note": "baseline history is KEPT across face-loss gaps (unlike the feature median)"},
        "approved_for_main": approved.get("value"),
        "evaluation": {"data": cj.get("datasets") or "MPEblink val", "event_recall": m["recall"], "event_precision": m["precision"],
                       "event_f1": m["event_f1"], "rate_mae_per_min": m["rate_mae"], "tracks": m["tracks"],
                       "protocol": "counting rule chosen 2-fold by clip; development numbers, final ones from the A36 and MPEblink test"},
        "checks": {**{k: float(v) for k, v in checks.items()}, "tolerance": TOL, "ok": bool(ok),
                   "host_cpu_ms_median": {"eye_per_frame": round(float(np.median(t_eye)), 3), "temporal": round(float(np.median(t_tmp)), 3)},
                   "host_note": "export machine CPU, NOT the phone"},
    }
    (a.out / "blink_v2.json").write_text(json.dumps(meta, indent=1))

    # parity fixture for the Kotlin tests: SYNTHETIC inputs only, expected outputs of this model
    srng = np.random.default_rng(123)
    windows = []
    for k in range(3):
        cu8 = synthetic_crops(srng, T)
        f = srng.normal(0, 1, (T, 12)).astype(np.float32).round(6)
        av = np.ones((T, 2), np.float32)
        prob, emb = pipeline(eye_run, temp_run, cu8.astype(np.float32) / 255.0, f, av)
        windows.append({"crops_uint8_b64": base64.b64encode(np.ascontiguousarray(cu8).tobytes()).decode(),
                        "crops_shape": [T, 2, 36, 60], "crops_layout": "C order [frame][eye: left, right][row][col], uint8; input = value / 255",
                        "feats": f.tolist(), "avail": av.tolist(),
                        "expected_embedding_newest": emb[-1].round(7).tolist(), "expected_prob": round(prob, 7)})
    sub = synthetic_feature_rows(np.random.default_rng(7))
    raw = np.stack([sub[c] for c in t3.RAW], 1)
    feature_case = {"raw_order": list(t3.RAW), "frames": sub["frame"].tolist(),
                    "raw": [[None if not np.isfinite(v) else float(v) for v in row] for row in raw],
                    "expected_feats": std_features(sub, mu, sd).round(6).tolist(),
                    "note": "made-up numbers for one person; frames 150-159 have no face (no rows): the 450-frame feature "
                            "median restarts at frame 160; frame 40 has iris_px = null (log -> NaN -> 0 after standardising). "
                            "Expected = the 12 standardised features (this model's mean / std) the phone must compute."}
    (a.out / "blink_v2_parity.json").write_text(json.dumps({"tolerance": TOL, "windows": windows, "feature_sequence": feature_case}))
    print(json.dumps(meta, indent=1))
    print(f"\n{'OK' if ok else 'CHECK FAILED'}: parity {checks}, files {sizes}")
    return meta


if __name__ == "__main__":
    main()
