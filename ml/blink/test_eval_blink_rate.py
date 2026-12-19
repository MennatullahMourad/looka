"""Blink-rate evaluation on SYNTHETIC clips (no MPEblink, no Drive)."""
import numpy as np
import pytest

from ml.blink import eval_blink_rate as er
from ml.blink import mpeblink_data as md
from ml.blink.test_train_mpeblink import _clip_file


def test_count_closed_runs_like_the_phone():
    c = np.array([0, 1, 0, 1, 1, 1, 0, 0, 1, 1])  # one 1-frame blink, one 3-frame blink, a run still closed at the end
    assert er.count_closed_runs(c.astype(bool), max_len=15) == 2
    long = np.r_[np.zeros(2), np.ones(20), np.zeros(2)].astype(bool)  # eyes shut 20 frames: not a blink
    assert er.count_closed_runs(long, max_len=15) == 0
    assert er.count_closed_runs(long, max_len=20) == 1


def test_hysteresis_matches_the_app_detector():
    s = np.array([0.1, 0.5, 0.4, 0.35, 0.2, 0.4, 0.5, 0.1])
    assert [int(c) for c in er.hysteresis_closed(s)] == [0, 1, 1, 1, 0, 0, 1, 0]


@pytest.fixture
def setup(tmp_path):
    rng = np.random.default_rng(0)
    d = tmp_path / "frames" / "val"
    d.mkdir(parents=True)
    for c in range(3):  # 600 frames at 25 fps = 24 s per track
        _clip_file(d / f"{c + 1}.npz", rng, n_frames=600, persons=2 if c == 0 else 1, gap=100 if c == 1 else None)
    np.savez(tmp_path / "mediapipe_scores.npz", fps_clip=np.array(["val/1", "val/2", "val/3"]), fps_value=np.array([25.0, 25.0, 25.0]))
    native = md.load_split(tmp_path / "frames", "val", patches=False)
    thin = md.thin_to_fps(native, md.load_fps(tmp_path / "mediapipe_scores.npz"), 15.0)
    perfect = thin["blink"].astype(np.float32)
    np.savez(tmp_path / "scores.npz", **{k: v for k, v in thin.items()},
             score_cnn=perfect, score_mp_temporal=np.zeros_like(perfect), score_mediapipe=np.ones_like(perfect))
    return tmp_path


def test_rates_perfect_none_and_always_closed(setup):
    res = er.main(["--scores", str(setup / "scores.npz"), "--frames", str(setup / "frames"), "--run-id", "t-rate",
                   "--runs-dir", str(setup / "runs"), "--bootstrap", "50"])
    assert res["cnn"]["tracks"] == 4  # clip 1 has 2 people
    # 3-frame blinks every 15 frames at 25 fps = 100 blinks/min; a perfect score finds (almost) all at 15 fps
    assert res["true_rate_mean"] == pytest.approx(100, abs=6)
    assert res["cnn"]["mae"] < 6
    assert res["mp_temporal"]["pred_blinks"] == 0 and res["mp_temporal"]["mae"] == pytest.approx(res["true_rate_mean"], rel=0.01)
    assert res["mediapipe"]["pred_blinks"] == 0  # always "closed": one endless run, never a blink
    assert res["mediapipe_app"]["mae"] < 6  # synthetic blendshape 0.2 open / 0.5 closed: the app's hysteresis finds them
    lo, hi = res["mae_cnn_minus_mp_temporal_ci95"]
    assert hi < 0


def test_refuses_non_val_scores(setup, tmp_path):
    with np.load(setup / "scores.npz") as z:
        cols = dict(z)
    cols["split"] = np.full(len(cols["split"]), "test")
    np.savez(tmp_path / "bad.npz", **cols)
    with pytest.raises(ValueError, match="val rows only"):
        er.main(["--scores", str(tmp_path / "bad.npz"), "--frames", str(setup / "frames"), "--run-id", "t-bad",
                 "--runs-dir", str(setup / "runs2")])


def test_tune_cv_picks_the_rule_on_the_other_fold():
    # 6 tracks in 6 clips; score 0.9 on blink frames, 0.35 on "looking down" noise frames, 0.0 otherwise
    truth, runs = {}, []
    for c in range(6):
        sc = [0.0] * 300
        for b in range(10, 290, 30):
            sc[b] = sc[b + 1] = 0.9
        for nz in range(25, 290, 60):
            sc[nz] = 0.35  # one-frame noise: counted as a blink at a low threshold or min_len 1
        key = f"val/{c}#0"
        truth[key] = {"clip": f"val/{c}", "blinks": 10, "minutes": 1.0}
        runs.append((key, sc))
    pred, chosen = er.tune_cv(runs, truth, min_sec=0, max_len=15, folds=2)
    assert all(v == 10 for v in pred.values())
    for close, _open, min_len in chosen.values():
        assert close > 0.35 or min_len == 2


def test_tune_mode_runs(setup):
    res = er.main(["--scores", str(setup / "scores.npz"), "--frames", str(setup / "frames"), "--run-id", "t-tune", "--tune",
                   "--runs-dir", str(setup / "runs3"), "--bootstrap", "20"])
    assert set(res["chosen_rules"]) == {"cnn", "mp_temporal", "mediapipe"}
    assert res["cnn"]["mae"] < 6  # perfect score: any sensible rule counts right on the held-out fold


def test_k9_grid_is_the_agreed_small_grid():
    g = er.k9_rule_grid()
    assert len(g) == 6 * 2 * 3
    assert {c for c, _, _ in g} == {0.30, 0.35, 0.40, 0.45, 0.50, 0.55}
    assert {round(c - o, 2) for c, o, _ in g} == {0.05, 0.10}
    assert {n for _, _, n in g} == {1, 2, 3}
    assert (0.45, 0.35, 2) in g and (0.30, 0.20, 1) in g


def test_fold_report_agreement_and_final_rule():
    truth, runs = {}, []
    for c in range(6):
        sc = [0.0] * 300
        for b in range(10, 290, 30):
            sc[b] = sc[b + 1] = 0.9
        key = f"val/{c}#0"
        truth[key] = {"clip": f"val/{c}", "blinks": 10, "minutes": 1.0}
        runs.append((key, sc))
    grid = er.k9_rule_grid()
    _, chosen = er.tune_cv(runs, truth, min_sec=0, max_len=15, folds=2, grid=grid)
    rep = er.fold_report(runs, truth, 0, 15, grid, chosen, fixed=(0.45, 0.36, 3))
    assert rep["folds_agree"]
    assert rep["final_rule_mae_in_sample"] == 0
    assert all(r["mae_held_out"] == 0 for r in rep["folds"].values())
    assert all(r["fixed_rule_mae"] == 10 for r in rep["folds"].values())  # min 3 misses every 2-frame blink


def test_tune_with_k9_grid_cnn_only(setup):
    res = er.main(["--scores", str(setup / "scores.npz"), "--frames", str(setup / "frames"), "--run-id", "t-k9", "--tune",
                   "--grid", "k9", "--tune-methods", "cnn", "--phone-rule", "0.45,0.36,2",
                   "--runs-dir", str(setup / "runs6"), "--bootstrap", "20"])
    assert set(res["chosen_rules"]) == {"cnn"}
    rules = [tuple(r["rule"]) for r in res["fold_reports"]["cnn"]["folds"].values()]
    assert all(r in er.k9_rule_grid() for r in rules)
    assert tuple(res["fold_reports"]["cnn"]["final_rule"]) in er.k9_rule_grid()


def test_phone_rule_row(setup):
    res = er.main(["--scores", str(setup / "scores.npz"), "--frames", str(setup / "frames"), "--run-id", "t-phone", "--tune",
                   "--phone-rule", "0.45,0.36,2", "--runs-dir", str(setup / "runs4"), "--bootstrap", "20"])
    assert res["phone_rule"] == {"close": 0.45, "open": 0.36, "min_len": 2}
    assert res["cnn_phone_rule"]["mae"] < 6  # perfect score, 3-frame blinks at 25 fps -> 1-2 frames at 15 fps; min 2 may drop a few
    res1 = er.main(["--scores", str(setup / "scores.npz"), "--frames", str(setup / "frames"), "--run-id", "t-phone1",
                    "--phone-rule", "0.45,0.36,1", "--runs-dir", str(setup / "runs5"), "--bootstrap", "20"])
    assert res1["cnn_phone_rule"]["mae"] == pytest.approx(res1["cnn"]["mae"], abs=1e-9)  # perfect 0/1 score: same as threshold 0.271
