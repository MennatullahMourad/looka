"""Made-up numbers only: these check the logic of the rules, not any threshold."""
import json

import pytest

from ml.quality import eval_session as ev
from ml.quality import session_rules as r

CFG = ev.load_config()


def frames(seconds, face=True, brightness=100.0, gray_std=None, start_ms=0, fps=10):
    return [{"tMs": start_ms + i * 1000 // fps, "face": face, "brightness": brightness, "gray_std": gray_std}
            for i in range(int(seconds * fps) + 1)]


def test_every_threshold_is_marked_provisional_with_a_source():
    for name, entry in json.loads(ev.CONFIG.read_text(encoding="utf-8")).items():
        assert entry["status"] == "provisional" and entry["source"], name


def test_is_dark_uses_the_median_and_an_empty_window_is_not_dark():
    assert r.is_dark([10, 10, 200], 40)
    assert not r.is_dark([10, 200, 200], 40)
    assert not r.is_dark([40, 40], 40)  # the limit itself is not dark
    assert not r.is_dark([], 40)


def test_covered_lens_needs_dark_and_uniform():
    assert r.is_camera_blocked(frames(4, brightness=3, gray_std=1), CFG)
    assert not r.is_camera_blocked(frames(4, brightness=3, gray_std=30), CFG)  # dark but not uniform
    assert not r.is_camera_blocked(frames(4, brightness=120, gray_std=1), CFG)  # uniform but bright
    assert not r.is_camera_blocked(frames(4, brightness=3), CFG)  # uniformity unknown: not guessed
    assert not r.is_camera_blocked(frames(1, brightness=3, gray_std=1), CFG)  # too short


def test_no_face_for_long_enough_while_the_screen_is_on():
    assert r.is_camera_blocked(frames(10, face=False), CFG)
    assert not r.is_camera_blocked(frames(9, face=False), CFG)
    assert not r.is_camera_blocked(frames(10, face=False), CFG, screen_on=False)
    assert not r.is_camera_blocked([], CFG)


def test_a_face_or_a_gap_restarts_the_no_face_run():
    seen_again = frames(8, face=False) + frames(0, start_ms=8100) + frames(8, face=False, start_ms=8200)
    assert not r.is_camera_blocked(seen_again, CFG)
    camera_stopped = frames(6, face=False) + frames(6, face=False, start_ms=60_000)
    assert not r.is_camera_blocked(camera_stopped, CFG)


def test_lux_rule():
    assert [r.lux_rule(v, CFG) for v in (0, 10, 300, 10000, 20000)] == ["too_dark", "ok", "ok", "ok", "too_bright"]
    with pytest.raises(ValueError):
        r.lux_rule(-1, CFG)


def test_landmark_jitter():
    assert r.landmark_jitter([40.0] * 8, [5.0] * 8, CFG) == 0
    assert r.landmark_jitter([40.0, 44.0] * 4, [5.0] * 8, CFG) > 1  # iris jumps about 10 % each frame
    assert r.landmark_jitter([40.0] * 8, [0.0, 10.0] * 4, CFG) == pytest.approx(2.0)  # 10 deg / 5 deg
    assert r.landmark_jitter([40.0, None] * 8, [None] * 16, CFG) is None  # no neighbouring pairs
    with pytest.raises(ValueError):
        r.landmark_jitter([1.0], [1.0, 2.0], CFG)


def test_eval_session_counts_per_run(tmp_path):
    lines = ["tMs,face,reliable,reason,brightness,headDeg,irisPx"]
    lines += [f"{i * 100},0,0,dark,5.0,," for i in range(200)]  # run 1: 20 s dark, no face
    lines += [f"{i * 100},1,1,,100.0,5.0,40.0" for i in range(30)]  # tMs goes back: run 2, 3 s normal
    (tmp_path / "logs").mkdir()
    (tmp_path / "logs" / "frames_20261213.csv").write_text("\n".join(lines), encoding="utf-8")

    one, two = ev.evaluate(tmp_path, CFG)

    assert (one["run"], one["windows"], one["dark"], one["jitter n/a"]) == (1, 20, 20, 20)
    assert one["blocked"] == 10  # from the second where 10 s without a face are reached
    assert (two["run"], two["windows"], two["dark"], two["blocked"], two["jitter high"]) == (2, 3, 0, 0, 0)
