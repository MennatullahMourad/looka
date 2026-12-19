"""Blink v2 pipeline: pure features on made-up landmarks / images (no MediaPipe, no real data)."""
from __future__ import annotations

import json
import math
import zipfile

import numpy as np
import pytest

from ml.common import blink_features as bf


def face_pts(open_ratio=0.3, roll_deg=0.0, cx=320.0, cy=240.0, eye_w=40.0, gap=60.0):
    """478 points; only the eye, corner and iris points are placed. EAR of both eyes == open_ratio."""
    p = np.zeros((478, 2))
    for sign, idx, iris in ((-1, bf.EAR_RIGHT, bf.IRIS_RIGHT_H), (1, bf.EAR_LEFT, bf.IRIS_LEFT_H)):
        ex = cx + sign * gap
        h = open_ratio * eye_w  # (|p2-p6| + |p3-p5|) / (2 w) = 2h / 2w
        p1x, p4x = (ex - sign * eye_w / 2, ex + sign * eye_w / 2) if sign < 0 else (ex - eye_w / 2, ex + eye_w / 2)
        p[idx[0]] = (p1x, cy)
        p[idx[3]] = (p4x, cy)
        for up, low, dx in ((idx[1], idx[5], -eye_w / 6), (idx[2], idx[4], eye_w / 6)):
            p[up] = (ex + dx, cy - h / 2)
            p[low] = (ex + dx, cy + h / 2)
        p[iris[0]] = (ex - 6, cy)
        p[iris[1]] = (ex + 6, cy)
    if roll_deg:
        a = math.radians(roll_deg)
        rot = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
        p = (p - (cx, cy)) @ rot.T + (cx, cy)
    return p


def test_thin_indices_to_15_fps():
    assert bf.thin_indices(6, 30).tolist() == [0, 2, 4]
    k = bf.thin_indices(250, 25)  # 10 s at 25 fps -> 150 frames
    assert len(k) == 150 and k[0] == 0 and np.all(np.diff(k) >= 1) and np.all(np.diff(k) <= 2)
    assert bf.thin_indices(10, 12).tolist() == list(range(10))  # slower than 15 fps: keep all


def test_ear_iris_and_rotation_invariance():
    p = face_pts(0.3)
    assert bf.ear(p, bf.EAR_LEFT) == pytest.approx(0.3)
    assert bf.ear(p, bf.EAR_RIGHT) == pytest.approx(0.3)
    assert bf.ear(face_pts(0.05), bf.EAR_LEFT) == pytest.approx(0.05)
    assert bf.iris_px(p) == pytest.approx(12.0)
    r = face_pts(0.3, roll_deg=25)
    assert bf.ear(r, bf.EAR_LEFT) == pytest.approx(0.3) and bf.iris_px(r) == pytest.approx(12.0)
    assert math.isnan(bf.iris_px(p[:468]))  # no iris points


def test_pitch_yaw_from_matrix():
    assert bf.pitch_yaw(np.eye(4)) == pytest.approx((0.0, 0.0))
    a = math.radians(20)
    rx = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
    ry = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
    assert bf.pitch_yaw(rx) == pytest.approx((20.0, 0.0))
    assert bf.pitch_yaw(ry) == pytest.approx((0.0, 20.0))


def test_square_crops_size_alignment_and_inside():
    cv2 = pytest.importorskip("cv2")
    img = np.zeros((480, 640, 3), np.uint8)
    p = face_pts(0.3)
    # paint the subject's left eye centre red, the right one green
    cv2.circle(img, (380, 240), 6, (255, 0, 0), -1)
    cv2.circle(img, (260, 240), 6, (0, 255, 0), -1)
    left, right, inside = bf.square_eye_crops(img, p)
    assert left.shape == right.shape == (64, 64, 3) and inside
    assert left[32, 32].tolist() == [255, 0, 0] and right[32, 32].tolist() == [0, 255, 0]
    # side = 2 x corner span = 80 px -> the 12 px dot is ~9.6 px wide in the 64 px crop
    assert 6 <= (left[32, :, 0] > 128).sum() <= 12
    # rolled face: still centred on the eye
    pr = face_pts(0.3, roll_deg=30)
    img2 = np.zeros_like(img)
    c = ((pr[bf.LEFT_CORNERS[0]] + pr[bf.LEFT_CORNERS[1]]) / 2).round().astype(int)
    cv2.circle(img2, tuple(int(v) for v in c), 6, (255, 0, 0), -1)
    l2, _, _ = bf.square_eye_crops(img2, pr)
    assert l2[32, 32].tolist() == [255, 0, 0]
    # eye near the border: inside = False
    _, _, inside = bf.square_eye_crops(img, face_pts(0.3, cx=30))
    assert not inside


def test_mpeblink_source_refuses_test_and_reads_labels(tmp_path):
    z = tmp_path / "MPEblink.zip"
    ann = {"length": 5, "width": 640, "height": 480,
           "person0": {"bbox": [[0, 0, 10, 10]] * 5, "blink": [[1, 2, 0]]},
           "person1": {"bbox": [None] * 5, "blink": []}}
    with zipfile.ZipFile(z, "w") as zf:
        for split, vid in (("val", "7"), ("val", "12"), ("test", "1")):
            zf.writestr(f"MPEblink/{split}/{vid}/annotation.json", json.dumps(ann))
            zf.writestr(f"MPEblink/{split}/{vid}/video.mp4", b"")
    src = bf.MPEblinkSource(z)
    clips = list(src.clips("val"))
    assert [c.clip_id for c in clips] == ["7", "12"]
    assert clips[0].persons[0][1].tolist() == [0, 1, 1, 0, 0]
    with pytest.raises(ValueError, match="refused"):
        list(src.clips("test"))
    assert bf.SOURCES["mpeblink"] is bf.MPEblinkSource
    assert {"mebal2", "eyeblink8", "talkingface"} <= set(bf.SOURCES)


def test_zip_listing_keeps_only_safe_videos():
    names = ["Fold1_part1/", "Fold1_part1/01/0.mov", "Fold1_part1/01/10.MP4", "Fold1_part1/02/5.m4v",
             "Fold1_part1/run.exe", "Fold1_part1/readme.txt", "../evil.mp4", "/abs/x.mp4", "Fold1_part1/03/a.sh"]
    videos, other = bf.safe_video_members(names)
    assert videos == ["Fold1_part1/01/0.mov", "Fold1_part1/01/10.MP4", "Fold1_part1/02/5.m4v"]
    assert set(other) == {"Fold1_part1/run.exe", "Fold1_part1/readme.txt", "../evil.mp4", "/abs/x.mp4", "Fold1_part1/03/a.sh"}


def test_rldd_source_lists_videos_with_state(tmp_path):
    z = tmp_path / "Fold1_part1.zip"
    with zipfile.ZipFile(z, "w") as zf:
        for n in ("Fold1_part1/01/0.mov", "Fold1_part1/01/10.mp4", "Fold1_part1/02/5.MOV", "Fold1_part1/x.bat"):
            zf.writestr(n, b"x")
    src = bf.RLDDSource(z)
    assert src.skipped == ["Fold1_part1/x.bat"]
    clips = list(src.clips("all"))
    assert [c.clip_id for c in clips] == ["01_0", "01_10", "02_5"]
    assert [bf.RLDDSource.state(c) for c in clips] == [0, 10, 5]
    assert clips[0].persons == {0: (None, None)}
    p = src.video(clips[1], tmp_path / "t")
    assert p.name == "10.mp4" and p.read_bytes() == b"x"


def test_jpeg_pack_roundtrip():
    pytest.importorskip("cv2")
    rng = np.random.default_rng(0)
    crops = [np.full((64, 64, 3), v, np.uint8) for v in (0, 128, 255)] + [rng.integers(0, 255, (64, 64, 3), np.uint8)]
    data, off = bf.jpeg_pack(crops, 85)
    assert off[0] == 0 and off[-1] == len(data) and len(off) == 5
    for i in range(3):
        back = bf.jpeg_unpack(data, off, i)
        assert back.shape == (64, 64, 3) and np.abs(back.astype(int) - crops[i]).max() <= 3


def test_iris_vertical_sign_scale_and_rotation():
    pts = np.zeros((478, 3))
    pts[33, :2], pts[133, :2] = (100, 200), (140, 200)  # right eye corners, image-left -> image-right
    pts[468, :2] = (120, 204)  # iris centre 4 px below the corner line, eye width 40
    v = bf.iris_vertical(pts, bf.RIGHT_CORNERS, bf.IRIS_RIGHT_C)
    assert v == pytest.approx(0.1)
    pts[468, :2] = (120, 196)
    assert bf.iris_vertical(pts, bf.RIGHT_CORNERS, bf.IRIS_RIGHT_C) == pytest.approx(-0.1)
    # same eye scaled x3 and rotated 30 deg in the image: same value
    th = np.deg2rad(30)
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    q = pts.copy()
    q[:, :2] = (pts[:, :2] * 3) @ R.T + 50
    assert bf.iris_vertical(q, bf.RIGHT_CORNERS, bf.IRIS_RIGHT_C) == pytest.approx(-0.1)
    assert np.isnan(bf.iris_vertical(pts[:468], bf.RIGHT_CORNERS, bf.IRIS_RIGHT_C))  # no iris points


def test_iris_vertical_matches_fixture():
    """Shared fixture for the Kotlin port (parity): >= 5 frames with expected float32 values."""
    from pathlib import Path

    fx = json.loads((Path(__file__).parent / "fixtures" / "iris_v_fixture.json").read_text())
    assert len(fx["frames"]) >= 5
    for f in fx["frames"]:
        pts = np.zeros((478, 3))
        pts[33, :2], pts[133, :2], pts[468, :2] = f["A"], f["B"], f["C"]
        got = np.float32(bf.iris_vertical(pts, bf.RIGHT_CORNERS, bf.IRIS_RIGHT_C))
        assert abs(float(got) - f["expected_iris_v_float32"]) <= 1e-5, f["name"]


def test_reading_filter_uses_mean_of_both_eyes_and_ignores_swap():
    rows = {"blink": np.zeros(3), "look_down_left": np.array([0.2, np.nan, 0.6]), "look_down_right": np.array([0.4, 0.5, np.nan]),
            "iris_v_left": np.array([0.1, -0.1, np.nan]), "iris_v_right": np.array([0.3, 0.1, np.nan])}
    ld, iv = bf.reading_filter_inputs(rows)
    assert np.allclose(ld, [0.3, 0.5, 0.6]) and np.allclose(iv[:2], [0.2, 0.0]) and np.isnan(iv[2])
    swapped = {"blink": rows["blink"], "look_down_left": rows["look_down_right"], "look_down_right": rows["look_down_left"],
               "iris_v_left": rows["iris_v_right"], "iris_v_right": rows["iris_v_left"]}
    ld2, iv2 = bf.reading_filter_inputs(swapped)
    assert np.allclose(ld, ld2) and np.allclose(iv, iv2, equal_nan=True)
    old = bf.reading_filter_inputs({"blink": np.zeros(2)})  # files made before 2026-12-05
    assert np.isnan(old[0]).all() and np.isnan(old[1]).all()


def test_eyeblink8_tag_parsing_and_source(tmp_path):
    import zipfile

    tag = "#start\nheader line\n1:-1:X:X:X:X:X:0:0:0:0\n2:0:X:C:X:C:X:0:0:0:0\n3:0:X:C:X:C:X:0:0:0:0\n4:-1:X\n5:1:X\n6:-1:X\n#end\n"
    flags, base, n_blinks = bf.tag_flags(bf.parse_tag(tag))
    assert base == 1 and n_blinks == 2 and flags.tolist() == [0, 1, 1, 0, 1, 0]
    flags0, base0, _ = bf.tag_flags(bf.parse_tag("0:-1\n1:3\n2:-1\n"))
    assert base0 == 0 and flags0.tolist() == [0, 1, 0]
    z = tmp_path / "eyeblink8.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("eyeblink8/1/26122013_223310_cam.avi", b"x")
        zf.writestr("eyeblink8/1/26122013_223310_cam.tag", tag)
        zf.writestr("eyeblink8/2/a.avi", b"x")  # no .tag -> unpaired, never extracted
        zf.writestr("eyeblink8/1/readme.txt", b"hi")
        zf.writestr("eyeblink8/run.sh", b"rm -rf /")
    src = bf.Eyeblink8Source(z)
    assert src.unpaired == ["eyeblink8/2/a.avi"]
    assert "eyeblink8/run.sh" in src.skipped and "eyeblink8/1/readme.txt" in src.skipped
    clips = list(src.clips("val"))
    assert len(clips) == 1 and clips[0].clip_id == "1_26122013_223310_cam" and clips[0].length == 6
    boxes, fl = clips[0].persons[0]
    assert boxes is None and fl.tolist() == [0, 1, 1, 0, 1, 0]
    with pytest.raises(ValueError):
        list(src.clips("train"))
    p = src.video(clips[0], tmp_path / "tmp")
    assert p.suffix == ".avi" and p.exists()


def test_mpeblink_test_split_needs_allow_test(tmp_path):
    import zipfile

    import pytest

    from ml.common import blink_features as bf
    z = tmp_path / "m.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("MPEblink/test/1/annotation.json", '{"width": 4, "height": 4, "length": 3}')
    with pytest.raises(ValueError):
        list(bf.MPEblinkSource(z).clips("test"))
    assert [c.clip_id for c in bf.MPEblinkSource(z, allow_test=True).clips("test")] == ["1"]
    with pytest.raises(SystemExit):
        bf.main(["--zip", str(z), "--split", "test", "--model", "x"])
