"""The counting fixture: expected blinks per case with the current rule (peak 0.70 / smooth 1 / refractory 2 / min 2)."""
from __future__ import annotations

import json

from ml.blink import blink_v2_fixtures as fx

RULE = ("peak", 0.70, 1, 2, 2)


def test_counting_fixture_cases(tmp_path):
    out = fx.main(["--out", str(tmp_path / "f.json")])
    data = json.loads((tmp_path / "f.json").read_text())
    assert data["rule"] == {"family": "peak", "fps": 15, "lookahead_frames": 2, "threshold": 0.7, "smooth_frames": 1,
                            "baseline_window_frames": 900, "refractory_frames": 2, "min_run_frames": 2, "max_run_frames": 15}
    got = {c["name"]: [(b["start"], b["end"]) for b in c["expected_blinks"]] for c in out["cases"]}
    assert got["refractory"] == [(30, 36), (80, 87), (130, 132), (136, 138)]  # gaps 1, 2 merged; 3 not
    assert got["run_length"] == [(80, 94), (220, 221)]  # 1 and 16 frames dropped
    assert (197, 199) in got["face_loss_gap"] and (221, 223) in got["face_loss_gap"]  # never merged across the gap
    assert len(got["steady"]) == 9 and got["session_start"] == [(40, 42)]
    assert all(c["prob"][i] is None for c in data["cases"] if c["name"] == "face_loss_gap" for i in range(200, 220))
    assert all(c["min_abs_x_minus_threshold"] >= 1e-4 for c in data["cases"])


def test_fixture_matches_counting_eval_on_rows():
    """Same events as counting_eval's per-run reference (peak_events) on each run of a case."""
    import numpy as np

    from ml.blink import counting_eval as ce

    case = next(c for c in fx.counting_fixture(RULE)["cases"] if c["name"] == "face_loss_gap")
    exp, _ = fx.expected_blinks(case["prob"], RULE)
    p = np.array([np.nan if v is None else v for v in case["prob"]])
    frames = np.flatnonzero(np.isfinite(p))
    rows = {"clip": np.array(["c"] * len(frames)), "person": np.zeros(len(frames), int), "frame": frames,
            "blink": np.zeros(len(frames), np.uint8)}
    prep = ce.prepare(rows)
    x = ce.baseline_x(p[frames], prep["runs"], 1, prep["tracks"])
    ref = []
    for r in prep["runs"]:
        ref += [(int(frames[r[0] + s]), int(frames[r[0] + e - 1])) for s, e in ce.peak_events(x[r], 0.70, 2, 2)]
    assert [(b["start"], b["end"]) for b in exp] == ref


def test_landmark_fixture_matches_blink_features():
    import numpy as np

    from ml.common import blink_features as bf

    lf = fx.landmark_fixture()
    assert lf["raw_order"] == ["ear_left", "ear_right", "bs_left", "bs_right", "pitch", "yaw", "iris_px"]
    for c in lf["cases"]:
        pts = np.asarray(c["landmarks_px"])
        assert pts.shape == (478, 2)
        r = c["expected_raw"]
        assert abs(r["ear_left"] - bf.ear(pts, bf.EAR_LEFT)) < 1e-12 and abs(r["ear_right"] - r["ear_left"]) > 0.005
        p, y = bf.pitch_yaw(np.asarray(c["transformation_matrix"]))
        assert abs(p - r["pitch"]) < 1e-9 and abs(y - r["yaw"]) < 1e-9
        assert abs(c["expected_raw_transformed"][6] - np.log(bf.iris_px(pts))) < 1e-12
    closed = next(c for c in lf["cases"] if c["name"].startswith("closed"))
    assert closed["expected_raw"]["ear_left"] < 0.1
