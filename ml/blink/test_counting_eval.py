"""counting_eval on made-up rows (no real data)."""
from __future__ import annotations

import numpy as np
import pytest

from ml.blink import counting_eval as ce


def rows_with_blinks(n_clips=6, n=600, seed=0):
    rng = np.random.default_rng(seed)
    parts = []
    for c in range(n_clips):
        y = np.zeros(n, np.uint8)
        for s in rng.choice(np.arange(10, n - 10, 20), 12, replace=False):
            y[s:s + 3] = 1
        parts.append({"clip": np.array([f"val/{c}"] * n), "person": np.zeros(n, int), "frame": np.arange(n), "blink": y})
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def test_hysteresis_and_events():
    s = np.array([0.1, 0.5, 0.4, 0.35, 0.1, 0.5, 0.1])
    assert ce.hysteresis(s, 0.45, 0.36).tolist() == [0, 1, 1, 0, 0, 1, 0]
    assert ce.blink_events(s, ("hyst", 0.45, 0.36, 1)) == [(1, 3), (5, 6)]
    assert ce.blink_events(s, ("hyst", 0.45, 0.36, 2)) == [(1, 3)]  # the 1-frame run is dropped
    long = np.r_[np.zeros(2), np.ones(20), np.zeros(2)]
    assert ce.blink_events(long, ("hyst", 0.5, 0.5, 1)) == []  # > 15 frames is not a blink


def test_perfect_score_gives_perfect_metrics():
    va = rows_with_blinks()
    prep = ce.prepare(va)
    r = ce.evaluate_tuned(prep, va["blink"].astype(float))
    mt = r["metrics"]
    assert mt["event_f1"] == pytest.approx(1.0) and mt["recall"] == 1.0 and mt["precision"] == 1.0
    assert mt["event_f1_iou50"] == pytest.approx(1.0) and mt["rate_mae"] == pytest.approx(0.0)
    assert mt["tracks"] == 6


def test_choice_prefers_f1_then_mae():
    va = rows_with_blinks()
    prep = ce.prepare(va)
    rng = np.random.default_rng(1)
    score = np.clip(va["blink"] * 0.6 + rng.normal(0, 0.15, len(va["blink"])), 0, 1)
    rules = ce.grid()
    stats = [ce.rule_stats(prep, score, r) for r in rules]
    i = ce.choose(prep, stats, rules, prep["clips"])
    s = [ce.summarize(prep, st, prep["clips"]) for st in stats]
    best_f1 = max(x["event_f1"] for x in s)
    assert s[i]["event_f1"] >= best_f1 - ce.TIE_F1
    assert s[i]["rate_mae"] == min(x["rate_mae"] for x in s if x["event_f1"] >= best_f1 - ce.TIE_F1)


def test_two_fold_uses_held_out_rules_and_split():
    va = rows_with_blinks(n_clips=8)
    prep = ce.prepare(va)
    a, b = ce.halves(prep["clips"])
    assert a and b and not (a & b) and (a | b) == set(prep["clips"])
    r = ce.evaluate_tuned(prep, va["blink"] * 0.9)
    assert set(r["held"]["clip"]) == set(prep["clips"]) and len(r["fold_rules"]) == 2


def test_bootstrap_is_paired_and_finite():
    va = rows_with_blinks()
    prep = ce.prepare(va)
    h1 = ce.evaluate_fixed(prep, va["blink"].astype(float), ("hyst", 0.5, 0.5, 1))["held"]
    h2 = ce.evaluate_fixed(prep, np.zeros(len(va["blink"])), ("hyst", 0.5, 0.5, 1))["held"]
    b = ce.bootstrap(prep, {"good": h1, "none": h2}, n=50)
    assert b["good"].shape == (50, 2) and np.all(b["good"][:, 0] == 1.0) and np.all(b["none"][:, 0] == 0.0)
    assert np.all(b["none"][:, 1] > 0)


def test_main_with_score_files(tmp_path, monkeypatch):
    from ml.blink import test_teacher3 as tt3

    rng = np.random.default_rng(4)
    tt3.write_split(tmp_path / "mpb", "val", 3, rng)
    va = ce.t3.load_features(tmp_path / "mpb", "val", with_crops=True)
    n = len(va["blink"])
    good = np.clip(va["blink"] * 0.8 + rng.normal(0, 0.1, n), 0, 1).astype(np.float32)
    f = tmp_path / "v2.val_scores.npz"
    np.savez(f, clip=np.asarray(va["clip"]).astype(str), person=va["person"], frame=va["frame"], blink=va["blink"], score=good)
    bad = tmp_path / "bad.npz"
    np.savez(bad, clip=np.asarray(va["clip"]).astype(str)[::-1], person=va["person"], frame=va["frame"], blink=va["blink"], score=good)
    monkeypatch.setattr(ce, "ROOT", tmp_path)
    out = ce.main(["--mpeblink", str(tmp_path / "mpb"), "--model", f"v2=scores:{f}", "--model", "blendshape=blendshape",
                   "--model", f"k9=scores:{f}", "--v2", "v2", "--bootstrap", "20", "--run-id", "smoke"])
    assert "approved_for_main" in out["results"] and "app_rule" in out["results"]["blendshape"]
    assert (tmp_path / "ml" / "runs" / "smoke.json").exists()
    with pytest.raises(SystemExit):
        ce.main(["--mpeblink", str(tmp_path / "mpb"), "--model", f"x=scores:{bad}", "--bootstrap", "0"])
    with pytest.raises(SystemExit):  # checkpoints only from ml/checkpoints
        ce.main(["--mpeblink", str(tmp_path / "mpb"), "--model", f"x=student:{f}", "--bootstrap", "0"])


def test_peak_family_baseline_refractory_and_causality():
    x = np.array([0, 0.9, 0.9, 0, 0.9, 0, 0, 0, 0.9, 0], float)
    assert ce.peak_events(x, 0.5, 0, 1) == [(1, 3), (4, 5), (8, 9)]
    assert ce.peak_events(x, 0.5, 1, 1) == [(1, 5), (8, 9)]  # gap of 1 frame inside the refractory period
    m = ce.causal_mean(np.arange(6, dtype=float), 3)
    assert m.tolist() == [0.0, 0.5, 1.0, 2.0, 3.0, 4.0]  # past frames only
    # a person whose open-eye score sits at 0.4: with the running baseline the blinks still stand out
    sc = np.full(1200, 0.4)
    for st in range(100, 1200, 100):
        sc[st:st + 3] = 0.9
    runs = [np.arange(1200)]
    xb = ce.baseline_x(sc, runs, 1)
    assert len(ce.peak_events(xb, 0.3, 0, 1)) == 11
    # causal: changing the future does not change the past
    sc2 = sc.copy()
    sc2[700:] = 0.0
    assert np.allclose(ce.baseline_x(sc2, runs, 3)[:700], ce.baseline_x(sc, runs, 3)[:700])


def test_perfect_score_peak_family():
    va = rows_with_blinks()
    prep = ce.prepare(va)
    r = ce.evaluate_tuned(prep, va["blink"].astype(float), ce.grid("peak"))
    assert r["metrics"]["event_f1"] == pytest.approx(1.0) and r["final_rule"][0] == "peak"


def test_vectorised_peak_equals_per_run_and_handles_nan():
    rng = np.random.default_rng(7)
    va = rows_with_blinks(n_clips=5, n=400, seed=3)
    keep = rng.random(len(va["blink"])) > 0.03  # gaps -> many short runs
    va = {k: v[keep] for k, v in va.items()}
    prep = ce.prepare(va)
    score = np.clip(va["blink"] * 0.7 + rng.normal(0, 0.2, len(va["blink"])), 0, 1)
    score[rng.random(len(score)) < 0.02] = np.nan
    xs = ce.x_cache(prep, score)
    for rule in [("peak", 0.3, 1, 0, 1), ("peak", 0.25, 3, 2, 2), ("peak", 0.5, 1, 4, 1)]:
        by_run = ce.peak_events_by_run(prep, xs[rule[2]], rule[1], rule[3], rule[4])
        for i, r in enumerate(prep["runs"]):
            ref = [(r[0] + a, r[0] + b) for a, b in ce.peak_events(xs[rule[2]][r], rule[1], rule[3], rule[4])]
            assert by_run.get(i, []) == ref
    assert np.isfinite(ce.causal_mean(np.array([1.0, np.nan, 3.0, 5.0]), 2)).all()
    assert ce.causal_mean(np.array([1.0, np.nan, 3.0, 5.0]), 2).tolist() == [1.0, 1.0, 3.0, 4.0]


def test_main_with_extra_dataset(tmp_path, monkeypatch):
    from ml.blink import test_teacher3 as tt3

    rng = np.random.default_rng(5)
    tt3.write_split(tmp_path / "mpb", "val", 3, rng)
    tt3.write_split(tmp_path / "eb8", "val", 2, rng)
    monkeypatch.setattr(ce, "ROOT", tmp_path)
    out = ce.main(["--mpeblink", str(tmp_path / "mpb"), "--extra", f"eyeblink8={tmp_path / 'eb8'}",
                   "--model", "blendshape=blendshape", "--bootstrap", "10", "--run-id", "smoke2"])
    assert set(out["datasets"]) == {"mpeblink_val", "eyeblink8"} and "eyeblink8 |" in out["table"]


def test_thin_to_12_fps_and_frozen_rules(tmp_path, monkeypatch):
    rows = {"clip": np.array(["a"] * 10 + ["b"] * 4), "person": np.zeros(14, int),
            "frame": np.r_[np.arange(10), np.array([0, 1, 3, 4])], "blink": np.zeros(14, np.uint8)}
    th = ce.thin_to_fps(rows, 12)
    assert th["frame"][th["clip"] == "a"].tolist() == [0, 1, 2, 3, 4, 5, 6, 7]  # frames 4 and 9 dropped, renumbered
    assert th["frame"][th["clip"] == "b"].tolist() == [0, 1, 3]  # the gap at 2 stays a gap; frame 4 dropped
    assert ce.thin_to_fps(rows, 15) is rows
    from ml.blink import test_teacher3 as tt3

    rng = np.random.default_rng(6)
    tt3.write_split(tmp_path / "mpb", "val", 3, rng)
    monkeypatch.setattr(ce, "ROOT", tmp_path)
    first = ce.main(["--mpeblink", str(tmp_path / "mpb"), "--model", "blendshape=blendshape", "--bootstrap", "0", "--run-id", "r15"])
    out = ce.main(["--mpeblink", str(tmp_path / "mpb"), "--model", "blendshape=blendshape", "--bootstrap", "0", "--run-id", "r12",
                   "--fps-sim", "12", "--rules-from", str(tmp_path / "ml" / "runs" / "r15.json")])
    assert out["fps_sim"] == 12 and out["results"]["blendshape"]["frozen_rule"] == first["results"]["blendshape"]["final_rule"]
    assert "at 12 fps" in out["table"] and "FROZEN" in out["table"]


def test_test_split_refused_without_flag_and_frozen_rules(tmp_path):
    import pytest

    from ml.blink import counting_eval as ce
    for args in (["--split", "test"], ["--split", "test", "--allow-test"],
                 ["--split", "test", "--rules-from", str(tmp_path / "r.json")]):
        with pytest.raises(SystemExit):
            ce.main(["--mpeblink", str(tmp_path), *args])
