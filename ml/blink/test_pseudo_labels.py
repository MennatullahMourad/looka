"""pseudo_labels on made-up data (no real data)."""
from __future__ import annotations

import csv
import json

import numpy as np

from ml.blink import pseudo_labels as pl


def test_zone_is_person_relative():
    rng = np.random.default_rng(0)
    ld = rng.normal(0.5, 0.02, 500)  # this person always looks a bit down
    iv = rng.normal(-0.04, 0.005, 500)
    ld[:10] = 0.9  # 10 clearly-down frames
    z = pl.zone(ld, iv, 3.0)
    assert z[:10].all() and z[10:].mean() < 0.05


def test_labels_ours_hybrid_and_filter():
    s = {"slot": np.arange(6), "person": np.zeros(6, np.int16),
         "q2": np.array([0.9, 0.9, 0.9, 0.1, 0.5, 0.9]), "q3": np.array([0.9, 0.6, 0.9, 0.1, 0.5, 0.9]),
         "p_bcnn": np.array([0.9, 0.9, 0.1, 0.1, 0.9, 0.9]),
         "look_down": np.array([0.1, 0.1, 0.1, 0.1, 0.1, 0.1]), "iris_v": np.zeros(6)}
    lab = pl.labels(s, None, False)
    assert lab["ours"].tolist() == [1, 255, 1, 0, 255, 1]
    assert lab["hybrid"].tolist() == [1, 1, 1, 0, 255, 1]  # row 1: one teacher sure + other >= .5 + blinkcnn
    s["look_down"] = np.array([0.1, 0.9, 0.9, 0.1, 0.1, 0.1])  # rows 1 and 2 look down
    s["look_down"] = np.r_[s["look_down"], np.full(50, 0.1)][:6]
    lab_f = pl.labels({**s, "look_down": np.array([0.1, 0.1, 0.1, 0.1, 0.1, 0.1])}, 3.0, True)
    assert lab_f["hybrid"].tolist() == lab["hybrid"].tolist()  # nobody looks down: no change


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def fake_session(root, rng):
    logs = root / "phone_logs" / "signal_log"
    logs.mkdir(parents=True)
    t0, wall0 = 0, 1_700_000_000_000
    frames, seconds, taps = [], [], []
    blink_ms = list(range(3000, 150000, 3500))
    for i in range(0, 160000, 66):
        near = any(0 <= i - b < 250 for b in blink_ms)
        fp = (i // 66) % 97 == 0  # some closed frames with no blink, while looking down
        closed = near or fp
        frames.append({"tMs": t0 + i, "face": "1", "blink": "1" if near and any(i - b < 66 for b in blink_ms if i >= b) else "0",
                       "blinkL": f"{0.8 if closed else 0.05:.3f}", "blinkR": f"{0.8 if closed else 0.05:.3f}",
                       "look_down_left": f"{0.6 if fp else 0.1 + rng.normal(0, 0.01):.3f}", "look_down_right": f"{0.6 if fp else 0.1:.3f}",
                       "iris_v_left": f"{-0.05 + rng.normal(0, 0.005):.4f}", "iris_v_right": "-0.05"})
    for s in range(0, 161):
        seconds.append({"tMs": s * 1000, "wallMs": wall0 + s * 1000})
    start = wall0
    taps.append({"run": "R1", "startMs": start, "kind": "start", "tapMs": "", "tapTime": "", "person": "A1"})
    for b in blink_ms:
        taps.append({"run": "R1", "startMs": start, "kind": "blink", "tapMs": wall0 + b + 300, "tapTime": "", "person": "A1"})
    taps.append({"run": "R1", "startMs": start, "kind": "stop", "tapMs": wall0 + 159000, "tapTime": "", "person": "A1"})
    write_csv(logs / "frames_20261211.csv", frames)
    write_csv(logs / "seconds_20261211.csv", seconds)
    write_csv(root / "taps_clean.csv", taps)


def test_main_smoke(tmp_path, monkeypatch):
    rng = np.random.default_rng(1)
    fake_session(tmp_path / "session", rng)
    rldd = tmp_path / "rldd"
    (rldd / "scores").mkdir(parents=True)
    (rldd / "blinkcnn").mkdir()
    for c in range(36):
        n = 200
        slot = np.arange(n, dtype=np.int32)
        p = np.where(np.arange(n) % 40 < 3, 0.95, 0.02).astype(np.float32)
        np.savez(rldd / "scores" / f"{c:02d}_0.npz", slot=slot, person=np.full(n, c, np.int16), p_t2=p, p_t3=p,
                 look_down=rng.normal(0.1, 0.01, n).astype(np.float32), iris_v=rng.normal(-0.05, 0.005, n).astype(np.float32))
        np.savez(rldd / "blinkcnn" / f"{c:02d}_0.npz", slot=slot, person=np.full(n, c, np.int16), p_bcnn=p)
    cal = tmp_path / "cal.json"
    ident = {"method": "platt", "a": 1.0, "b": 0.0}
    cal.write_text(json.dumps({"teacher2": ident, "teacher3": ident}))
    monkeypatch.setattr(pl, "ROOT", tmp_path)
    out = pl.main(["--session", str(tmp_path / "session"), "--rldd", str(rldd), "--calibration", str(cal)])
    assert out["dev_read"]["taps"] > 30 and out["dev_read"]["tp_frames"] > 0
    assert out["pseudo"]["ours"]["rows"] == 36 * 200
    with np.load(rldd / "pseudo" / "hybrid" / "00_0.npz") as z:
        assert set(np.unique(z["label"])) <= {0, 1, 255} and len(z["soft"]) == 200
