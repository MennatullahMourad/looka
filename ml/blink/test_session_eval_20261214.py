"""Synthetic Dec 14 log + taps (made-up numbers, no real data) for session_eval_20261214."""
from __future__ import annotations

import csv

import pytest

from ml.blink import session_eval_20261214 as se
from ml.blink.a36_eval import read_csv
from ml.blink.session_eval_20261211 import read_runs

FPS = 15
COLS = ["tMs", "face", "reliable", "blinkL", "blinkR", "k9Score", "v2Score", "v2ForTMs"]
WALL0 = 1_765_700_000_000  # ms, any epoch


def make_session(n_people=3, sec=70, every_s=1.3, v2_good=True, gap=False, bad_for=False, drop_v2=False):
    """One service run; person p sits from p*sec to (p+1)*sec. Blinks of 3 frames every `every_s` s; the
    observer taps 0.3 s after the blink starts."""
    frames, taps = [], []
    n = n_people * sec * FPS
    blink_frames = set()
    onsets = []
    t = 2.0
    while t < n_people * sec - 2:
        f0 = int(t * FPS)
        if t % sec < sec - 1.5:  # no blink straddles two people (real sessions have breaks between runs)
            onsets.append(f0)
            blink_frames |= {f0, f0 + 1, f0 + 2}
        t += every_s
    for i in range(n):
        tms = round(i * 1000 / FPS)
        lost = gap and 300 <= i < 330
        b = i in blink_frames
        v2 = (0.95 if b else 0.05) if v2_good else 0.05 + 0.01 * (i % 3)
        r = {"tMs": str(tms), "face": "0" if lost else "1", "reliable": "1",
             "blinkL": "" if lost else ("0.60" if b else "0.05"), "blinkR": "" if lost else ("0.55" if b else "0.05"),
             "k9Score": "" if lost else ("0.90" if b else "0.10"),
             "v2Score": "" if lost else f"{v2:.3f}", "v2ForTMs": "" if lost else str(tms + (66 if bad_for else 0))}
        if drop_v2:
            del r["v2Score"], r["v2ForTMs"]
        frames.append(r)
    seconds = [{"tMs": str(k * 1000), "wallMs": str(WALL0 + k * 1000)} for k in range(n // FPS + 1)]
    for p in range(n_people):
        start = WALL0 + p * sec * 1000
        stop = start + sec * 1000
        rows = [("blink", WALL0 + round(f0 * 1000 / FPS) + 300) for f0 in onsets]
        rows = [(k, ms) for k, ms in rows if start <= ms <= stop]
        for k, ms in rows + [("stop", stop)]:
            taps.append({"run": "R1", "startMs": str(start), "kind": k, "tapMs": str(ms), "tapTime": "", "person": f"P{p}"})
    return frames, seconds, read_runs(taps)


def test_good_v2_passes():
    frames, seconds, runs = make_session()
    res = se.evaluate(frames, seconds, runs)
    assert res["b_used"], res["reasons"]
    assert res["tapped_blinks"] >= 150 and len(res["people"]) == 3
    for m in ("v2", "blendshape", "k9 (shadow)"):
        assert res["pooled"][m]["event_f1"] == pytest.approx(1.0)
        assert res["pooled"][m]["rate_mae"] == pytest.approx(0.0)
    assert res["decision"]["b_passed"]


def test_flat_v2_fails():
    frames, seconds, runs = make_session(v2_good=False)
    res = se.evaluate(frames, seconds, runs)
    assert res["b_used"]
    assert res["pooled"]["v2"]["event_f1"] < 0.1
    assert not res["decision"]["b_passed"]


def test_face_loss_gap_keeps_working():
    frames, seconds, runs = make_session(gap=True)
    res = se.evaluate(frames, seconds, runs)
    assert res["b_used"] and res["pooled"]["v2"]["event_f1"] > 0.95


def test_v2_for_tms_mismatch_not_used():
    frames, seconds, runs = make_session(bad_for=True)
    res = se.evaluate(frames, seconds, runs)
    assert not res["b_used"] and any("v2ForTMs" in r for r in res["reasons"])


def test_missing_column_not_used_no_crash():
    frames, seconds, runs = make_session(drop_v2=True)
    res = se.evaluate(frames, seconds, runs)
    assert not res["b_used"] and "pooled" not in res
    assert any("missing columns" in r for r in res["reasons"])


def test_too_few_people_and_taps():
    frames, seconds, runs = make_session(n_people=2, every_s=3.0)
    res = se.evaluate(frames, seconds, runs)
    assert not res["b_used"]
    assert any("people" in r for r in res["reasons"]) and any("tapped blinks" in r for r in res["reasons"])


def test_ties_go_to_v2():
    bs = {"event_f1": 0.70, "rate_mae": 3.0}
    assert se.decide({"event_f1": 0.65, "rate_mae": 4.0}, bs)["b_passed"]
    assert not se.decide({"event_f1": 0.649, "rate_mae": 4.0}, bs)["b_passed"]
    assert not se.decide({"event_f1": 0.80, "rate_mae": 4.01}, bs)["b_passed"]


def test_cli_end_to_end(tmp_path, capsys):
    frames, seconds, runs = make_session()
    logs = tmp_path / "phone_logs" / "signal_log"
    logs.mkdir(parents=True)
    for name, rows in (("frames_20261214.csv", frames), ("seconds_20261214.csv", seconds)):
        with open(logs / name, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    taps = []
    for p, r in runs:
        taps += [{"run": r.name, "startMs": str(round(r.start * 1000)), "kind": "blink", "tapMs": str(round(t * 1000)),
                  "tapTime": "", "person": p} for t in r.taps]
        taps.append({"run": r.name, "startMs": str(round(r.start * 1000)), "kind": "stop", "tapMs": str(round(r.stop * 1000)),
                     "tapTime": "", "person": p})
    with open(tmp_path / "taps_clean.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(taps[0]))
        w.writeheader()
        w.writerows(taps)
    out = tmp_path / "b.json"
    res = se.main(["--session", str(tmp_path), "--out", str(out)])
    assert res["decision"]["b_passed"] and out.exists()
    assert capsys.readouterr().out.startswith("frames ")
    assert len(read_csv(logs / "frames_20261214.csv")) == len(frames)


def test_observer_agreement_known_counts():
    _, _, runs = make_session()
    runs2 = []
    from copy import deepcopy
    for p, r in runs:
        r2 = deepcopy(r)
        r2.start += 1.0  # observer 2 pressed start a second later
        r2.taps = [t + 0.2 for k, t in enumerate(r.taps) if k % 10 != 0]  # taps 0.2 s later, misses every 10th
        runs2.append((p, r2))
    agree = se.observer_agreement(runs, runs2)
    assert len(agree["per_run"]) == 3
    for row in agree["per_run"]:
        assert row["matched"] == row["observer 2"]  # every observer-2 tap has a partner
    assert 0.9 < agree["human_f1"] < 0.97


def test_cli_with_second_observer(tmp_path, capsys):
    frames, seconds, runs = make_session()
    logs = tmp_path / "phone_logs" / "signal_log"
    logs.mkdir(parents=True)
    for name, rows in (("frames_20261216.csv", frames), ("seconds_20261216.csv", seconds)):
        with open(logs / name, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    for fname, delay, skip in (("taps_clean.csv", 0.0, None), ("taps_observer2.csv", 0.15, 7)):
        taps = []
        for p, r in runs:
            st = str(round(r.start * 1000))
            taps += [{"run": r.name, "startMs": st, "kind": "blink", "tapMs": str(round((t + delay) * 1000)), "tapTime": "",
                      "person": p} for k, t in enumerate(r.taps) if skip is None or k % skip]
            taps.append({"run": r.name, "startMs": st, "kind": "stop", "tapMs": str(round(r.stop * 1000)), "tapTime": "", "person": p})
        with open(tmp_path / fname, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(taps[0]))
            w.writeheader()
            w.writerows(taps)
    res = se.main(["--session", str(tmp_path)])
    assert res["observer2"]["pooled"]["v2"]["recall"] == pytest.approx(1.0)
    assert 0.9 < res["human_agreement"]["human_f1"] < 1.0
    assert "human F1 (pooled)" in capsys.readouterr().out
