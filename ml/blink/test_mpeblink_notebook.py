"""Tests for the blendshape columns of ml/notebooks/prepare_mpeblink_colab.ipynb.

The notebook's processing cell is executed as it is (so what is tested is what Colab will run), but
MediaPipe's *model* is replaced by a scripted stand-in: no .task file, no real face. So this checks
the plumbing - which face's scores are kept, NaN where there is no matched face, the saved columns -
and says nothing about how good MediaPipe's real blendshape scores are.

Run from the repo root:  python -m pytest ml/blink/test_mpeblink_notebook.py -v
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
pytest.importorskip("mediapipe")

NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks" / "prepare_mpeblink_colab.ipynb"
FRAME = 200                      # synthetic frames are FRAME x FRAME pixels
BOX = (60, 60, 140, 140)         # labelled face box x0, y0, x1, y1 (80 x 80)
# find_landmarks crops a square of side 80 * FACE_PAD = 128 px centred on the box -> crop is (36 .. 164)
CROP0, CROP_SIDE = 36, 128


# ------------------------------------------------------------------ the notebook cell
@pytest.fixture(scope="module")
def nb():
    """Namespace after running the notebook's processing cell (eye_crop + MediaPipe helpers)."""
    cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
    cell = next(c for c in cells if c["cell_type"] == "code" and "def find_landmarks" in "".join(c["source"]))
    ns: dict = {}
    exec(compile("".join(cell["source"]), str(NOTEBOOK), "exec"), ns)
    return SimpleNamespace(**ns)


# ------------------------------------------------------------------ scripted MediaPipe
def _face(x0, y0, x1, y1):
    """478 landmarks inside the rectangle (frame pixels), as MediaPipe returns them: normalised to the crop."""
    rng = np.random.default_rng(0)
    xs = rng.uniform(x0, x1, 478)
    ys = rng.uniform(y0, y1, 478)
    xs[0], ys[0], xs[1], ys[1] = x0, y0, x1, y1                  # make the rectangle exactly the face box
    w, h = x1 - x0, y1 - y0
    for idx, fx, fy in ((33, .30, .40), (133, .45, .40), (362, .55, .40), (263, .70, .40)):   # eye corners
        xs[idx], ys[idx] = x0 + fx * w, y0 + fy * h
    return [SimpleNamespace(x=(x - CROP0) / CROP_SIDE, y=(y - CROP0) / CROP_SIDE) for x, y in zip(xs, ys)]


def _scores(left, right):
    """Blendshape list for one face: the two blink entries among a few others, like the real output."""
    return [SimpleNamespace(category_name="_neutral", score=0.7),
            SimpleNamespace(category_name="eyeBlinkLeft", score=left),
            SimpleNamespace(category_name="eyeBlinkRight", score=right),
            SimpleNamespace(category_name="jawOpen", score=0.2)]


def _result(faces, blendshapes):
    return SimpleNamespace(face_landmarks=faces, face_blendshapes=blendshapes)


MATCHING = (60, 60, 140, 140)      # same rectangle as the labelled box -> IoU 1.0
BARELY = (130, 130, 190, 190)      # overlaps the labelled box by 10 x 10 px -> IoU ~0.01 (< MIN_IOU)


class ScriptedLandmarker:
    """detect() hands out the prepared results one after the other, one per call."""

    def __init__(self, results):
        self.results = list(results)
        self.calls = 0

    def detect(self, _image):
        self.calls += 1
        return self.results.pop(0)


def _rgb():
    return np.random.default_rng(1).integers(0, 256, (FRAME, FRAME, 3), dtype=np.uint8)


# ------------------------------------------------------------------ make_landmarker
def test_make_landmarker_asks_mediapipe_for_blendshapes(nb, monkeypatch):
    seen = {}

    def fake_create(options):
        seen["options"] = options
        return "landmarker"

    monkeypatch.setattr(nb.vision.FaceLandmarker, "create_from_options", staticmethod(fake_create))
    assert nb.make_landmarker("some/model.task") == "landmarker"
    assert seen["options"].output_face_blendshapes is True
    assert seen["options"].num_faces == 2                         # unchanged from before


# ------------------------------------------------------------------ blink_scores
def test_blink_scores_reads_the_two_blink_entries_of_face_k(nb):
    res = _result([None, None], [_scores(0.1, 0.2), _scores(0.8, 0.9)])
    assert nb.blink_scores(res, 0) == (0.1, 0.2)
    assert nb.blink_scores(res, 1) == (0.8, 0.9)                  # left first, right second


@pytest.mark.parametrize("blendshapes", [[], None, [[SimpleNamespace(category_name="jawOpen", score=1.0)]]])
def test_blink_scores_is_nan_when_blendshapes_are_missing(nb, blendshapes):
    left, right = nb.blink_scores(_result([None], blendshapes), 0)
    assert math.isnan(left) and math.isnan(right)


def test_blink_scores_is_nan_for_a_face_without_scores(nb):
    left, right = nb.blink_scores(_result([None, None], [_scores(0.1, 0.2)]), 1)     # only one entry for two faces
    assert math.isnan(left) and math.isnan(right)


# ------------------------------------------------------------------ find_landmarks
def test_find_landmarks_returns_the_scores_of_the_best_overlapping_face(nb):
    # the right face is the SECOND one, so using index 0 (or the last) would give the wrong scores
    res = _result([_face(*BARELY), _face(*MATCHING), _face(*BARELY)],
                  [_scores(0.9, 0.9), _scores(0.25, 0.75), _scores(0.5, 0.5)])
    pts, o, bs = nb.find_landmarks(_rgb(), BOX, ScriptedLandmarker([res]))
    assert pts.shape == (478, 2)
    assert o == pytest.approx(1.0, abs=1e-6)
    assert bs == (0.25, 0.75)


def test_find_landmarks_without_a_face_gives_nan(nb):
    pts, o, bs = nb.find_landmarks(_rgb(), BOX, ScriptedLandmarker([_result([], [])]))
    assert pts is None and o == 0.0
    assert all(math.isnan(v) for v in bs)


def test_find_landmarks_with_a_tiny_crop_does_not_call_mediapipe(nb):
    lm = ScriptedLandmarker([])
    pts, o, bs = nb.find_landmarks(_rgb(), (10, 10, 12, 12), lm)       # 2 px box -> crop < 8 px
    assert pts is None and o == 0.0 and all(math.isnan(v) for v in bs) and lm.calls == 0


# ------------------------------------------------------------------ process_video
@pytest.fixture
def video(tmp_path):
    path = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (FRAME, FRAME))
    if not writer.isOpened():
        pytest.skip("this OpenCV build cannot write MJPG video")
    rng = np.random.default_rng(2)
    for _ in range(6):
        writer.write(rng.integers(0, 256, (FRAME, FRAME, 3), dtype=np.uint8))
    writer.release()
    return path


def test_process_video_saves_blendshape_scores_only_for_matched_faces(nb, video):
    ann = {"width": FRAME, "height": FRAME, "length": 6,
           "person0": {"bbox": [[60, 60, 80, 80]] * 6, "blink": [[3, 3]]}}      # [x, y, w, h] = BOX
    lm = ScriptedLandmarker([
        _result([_face(*MATCHING)], [_scores(0.1, 0.2)]),          # f0 ok
        _result([], []),                                           # f1 no face
        _result([_face(*BARELY)], [_scores(0.9, 0.95)]),           # f2 someone else's face -> scores must not be kept
        _result([_face(*MATCHING)], [_scores(0.6, 0.7)]),          # f3 ok (labelled blink)
        _result([_face(*MATCHING)], []),                           # f4 face but no blendshapes
        _result([_face(*MATCHING)], [_scores(1.0, 0.0)]),          # f5 ok
    ])
    out, info = nb.process_video(video, ann, lm)

    assert lm.calls == 6 == info["mp_calls"]
    assert out["status"].tolist() == [nb.OK, nb.NO_FACE, nb.WRONG_FACE, nb.OK, nb.OK, nb.OK]
    assert out["blink"].tolist() == [0, 0, 0, 1, 0, 0]
    for name in ("bs_blink_left", "bs_blink_right"):
        assert out[name].dtype == np.float16 and out[name].shape == out["frame"].shape
    left, right = out["bs_blink_left"].astype(float), out["bs_blink_right"].astype(float)
    nan = [1, 2, 4]                                                 # no face / wrong face / no blendshapes
    assert np.isnan(left[nan]).all() and np.isnan(right[nan]).all()
    assert left[[0, 3, 5]] == pytest.approx([0.1, 0.6, 1.0], abs=1e-3)
    assert right[[0, 3, 5]] == pytest.approx([0.2, 0.7, 0.0], abs=1e-3)
    # the columns that were already there are still there and consistent
    assert out["img"].tolist() == [0, -1, -1, 1, 2, 3] and out["left"].shape == (4, 36, 60, 3)
    assert set(out) >= {"frame", "person", "blink", "status", "inside", "iou", "img",
                        "eye_w_left", "eye_w_right", "left", "right"}


def test_process_video_two_persons_keep_their_own_scores(nb, video):
    ann = {"width": FRAME, "height": FRAME, "length": 6,
           "person0": {"bbox": [[60, 60, 80, 80]] + [None] * 5, "blink": []},
           "person1": {"bbox": [[60, 60, 80, 80]] + [None] * 5, "blink": []}}
    lm = ScriptedLandmarker([
        _result([_face(*MATCHING)], [_scores(0.3, 0.4)]),          # frame 0, person 0
        _result([_face(*MATCHING)], [_scores(0.8, 0.85)]),         # frame 0, person 1
    ])
    out, _ = nb.process_video(video, ann, lm)
    assert out["person"].tolist() == [0, 1]
    assert out["bs_blink_left"].astype(float).tolist() == pytest.approx([0.3, 0.8], abs=1e-3)
    assert out["bs_blink_right"].astype(float).tolist() == pytest.approx([0.4, 0.85], abs=1e-3)


def test_process_video_with_no_labelled_faces_gives_empty_score_columns(nb, video):
    ann = {"width": FRAME, "height": FRAME, "length": 6, "person0": {"bbox": [None] * 6, "blink": []}}
    out, info = nb.process_video(video, ann, ScriptedLandmarker([]))
    assert info["mp_calls"] == 0
    assert out["bs_blink_left"].shape == out["bs_blink_right"].shape == (0,)
    assert out["bs_blink_left"].dtype == np.float16
