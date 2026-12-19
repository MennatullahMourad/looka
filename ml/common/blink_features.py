"""Blink v2 data pipeline: per-frame eye crops + MediaPipe features from blink videos, at a fixed rate (15 fps).

Decision 2026-12-04 (Menna): blink v2 = our own multimodal temporal model (eye crops + MediaPipe landmarks /
blendshapes -> small temporal network). This module makes its inputs. One row per (kept frame, labelled person):
  * left60 / right60   uint8 [36, 60] gray     our RT-BENE-style patch (ml/scripts/eye_crop.py, same as the phone)
  * left64 / right64   uint8 [64, 64, 3] RGB   square crop, side = 2.0 x the eye's corner-to-corner span, aligned
                                               to the eye line (the crop BlinkLinMulT v2 expects)
  * ear_left / ear_right       eye aspect ratio (6 MediaPipe points per eye)
  * pitch / yaw                head angles (deg) from MediaPipe's facial transformation matrix (sign: see pitch_yaw)
  * iris_px                    mean horizontal iris diameter of both eyes (px, source frame)
  * bs_left / bs_right         MediaPipe eyeBlinkLeft / eyeBlinkRight blendshapes
  * look_down_left / _right    MediaPipe eyeLookDownLeft / eyeLookDownRight blendshapes (added 2026-12-05)
  * iris_v_left / _right       iris centre below (+) / above (-) the eye-corner line, / corner distance (added
                               2026-12-05; for the reading filter on RLDD pseudo-labels). Files made before have
                               neither column: readers must treat them as optional.
  * frame / slot               source frame number / 15 fps sample number (consecutive slots = consecutive samples)
  * blink                      label 0/1; status 0 ok / 1 no face / 2 someone else's face / 3 crop failed
Everything numeric is NaN and crops are zero when status != 0. "left" = the subject's left eye.
Frames are kept at `target_fps` (thin_indices), so the rows look like the phone's 15 fps stream.

Sources: a source yields clips (id, split, fps, frames, per-person boxes and labels). MPEblink is built in.
mEBAL2, Eyeblink8 and TalkingFace get their own Source class when the data is here (SOURCES) - the feature code
below does not change. Test splits are refused: MPEblink test is never read (only for the final report, later).
Output: ml/data/processed/<source>/<split>/<clip>.npz (gitignored; numbers + eye crops only, never full frames).
"""
from __future__ import annotations

import json
import math
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Protocol

import numpy as np

# MediaPipe Face Mesh indices (478 points with iris)
EAR_RIGHT = (33, 160, 158, 133, 153, 144)  # p1 outer, p2, p3 upper, p4 inner, p5, p6 lower (subject's right eye)
EAR_LEFT = (362, 385, 387, 263, 373, 380)  # p1 inner, p2, p3 upper, p4 outer, p5, p6 lower (subject's left eye)
IRIS_RIGHT_H = (469, 471)  # horizontal ends of the right iris ring (centre 468)
IRIS_LEFT_H = (474, 476)  # horizontal ends of the left iris ring (centre 473)
IRIS_RIGHT_C, IRIS_LEFT_C = 468, 473  # iris centres
RIGHT_CORNERS = (33, 133)
LEFT_CORNERS = (362, 263)
SQUARE_SIDE = 64
SQUARE_SPAN = 2.0

OK, NO_FACE, WRONG_FACE, CROP_FAIL = 0, 1, 2, 3
MIN_IOU = 0.3
FACE_PAD = 1.6


# ------------------------------------------------------------------ pure features (unit-tested)
def thin_indices(n_frames: int, fps: float, target_fps: float = 15.0) -> np.ndarray:
    """Frame indices kept when a fps video is read at target_fps: sample k (time k / target_fps) takes source frame
    round(k * fps / target_fps), the same rule as mpeblink_data.thin_to_fps (fps15-001, rate15-*), so sample k's
    position in this array is its 15 fps frame number."""
    if fps <= target_fps or n_frames <= 0:
        return np.arange(max(n_frames, 0))
    k_max = int(np.floor((n_frames - 1) * target_fps / fps))
    src = np.rint(np.arange(k_max + 1) * fps / target_fps).astype(np.int64)
    return src[src < n_frames]


def ear(pts: np.ndarray, idx: tuple[int, ...]) -> float:
    """(|p2-p6| + |p3-p5|) / (2 |p1-p4|); NaN when the eye has no width."""
    p = np.asarray(pts, dtype=np.float64)[list(idx), :2]
    w = np.linalg.norm(p[0] - p[3])
    if w <= 1e-9:
        return float("nan")
    return float((np.linalg.norm(p[1] - p[5]) + np.linalg.norm(p[2] - p[4])) / (2 * w))


def iris_px(pts: np.ndarray) -> float:
    """Mean horizontal iris diameter (px) of both eyes; needs the 478-point mesh."""
    p = np.asarray(pts, dtype=np.float64)
    if len(p) < 478:
        return float("nan")
    d = [np.linalg.norm(p[a, :2] - p[b, :2]) for a, b in (IRIS_RIGHT_H, IRIS_LEFT_H)]
    return float(np.mean(d))


def iris_vertical(pts: np.ndarray, corners: tuple[int, int], centre: int) -> float:
    """iris_v: how far the iris centre is below (+) or above (-) the eye-corner line, in eye widths.

    Exact definition (the Kotlin port must match it; fixture: ml/common/fixtures/iris_v_fixture.json):
      A = pts[corners[0]].xy, B = pts[corners[1]].xy, C = pts[centre].xy   (image pixels, x right, y down)
      w = |B - A|;  u = (B - A) / w;  n = (-u.y, u.x)   (u turned +90 deg)
      iris_v = dot(C - (A + B) / 2, n) / w
    Subject's right eye: corners (33, 133), centre 468. Subject's left eye: corners (362, 263), centre 473.
    Both corner pairs run towards image-right on an upright face, so n points down and + = looking down.
    Invariant to image scale, shift and in-plane rotation. NaN when there are fewer than 478 points or w <= 1e-9.
    Computed in float64, stored as float16 in the .npz files."""
    p = np.asarray(pts, dtype=np.float64)
    if len(p) < 478:
        return float("nan")
    a, b, c = p[corners[0], :2], p[corners[1], :2], p[centre, :2]
    w = np.linalg.norm(b - a)
    if w <= 1e-9:
        return float("nan")
    u = (b - a) / w
    n = np.array([-u[1], u[0]])
    return float(np.dot(c - (a + b) / 2, n) / w)


def reading_filter_inputs(rows) -> tuple[np.ndarray, np.ndarray]:
    """The two numbers the RLDD reading filter uses, per row: (mean look_down, mean iris_v) of BOTH eyes.

    Left/right convention in this file: "left" = the SUBJECT's left eye = MediaPipe corners (362, 263), iris centre
    473, blendshape eyeLookDownLeft; "right" = the subject's right eye = (33, 133), 468, eyeLookDownRight. Whether
    MediaPipe's blendshape "Left" means the subject's or the image's left is not checked, and Android code may mirror
    the camera image, so the filter never uses one eye: it uses the mean of the two (nanmean, so one missing eye
    still gives a value). Swapping left and right therefore cannot change the filter. Rows without both columns
    (files made before 2026-12-05) give NaN."""
    def col(k):
        return np.asarray(rows[k], np.float64) if k in rows else np.full(len(rows["blink"]), np.nan)

    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN rows -> NaN, no warning
        ld = np.nanmean(np.stack([col("look_down_left"), col("look_down_right")]), axis=0)
        iv = np.nanmean(np.stack([col("iris_v_left"), col("iris_v_right")]), axis=0)
    return ld, iv


def pitch_yaw(matrix: np.ndarray) -> tuple[float, float]:
    """Pitch and yaw (deg) from a 4x4 (or 3x3) rotation matrix, R = Rz(roll) Ry(yaw) Rx(pitch).
    The sign of pitch for "looking down" on MediaPipe's matrix is NOT checked yet (as on the phone, QualityGuard)."""
    r = np.asarray(matrix, dtype=np.float64)[:3, :3]
    pitch = math.degrees(math.atan2(r[2, 1], r[2, 2]))
    yaw = math.degrees(math.atan2(-r[2, 0], math.hypot(r[2, 1], r[2, 2])))
    return pitch, yaw


def square_eye_crops(image: np.ndarray, pts: np.ndarray, side: int = SQUARE_SIDE, span: float = SQUARE_SPAN):
    """Square crops (side x side, channels kept) of both eyes, side = span x corner distance, rotated so the line
    between the two eye centres is horizontal. Returns (left, right, inside) or (None, None, False)."""
    import cv2

    p = np.asarray(pts, dtype=np.float64)[:, :2]
    h, w = image.shape[:2]
    r_c = (p[RIGHT_CORNERS[0]] + p[RIGHT_CORNERS[1]]) / 2
    l_c = (p[LEFT_CORNERS[0]] + p[LEFT_CORNERS[1]]) / 2
    angle = math.degrees(math.atan2(l_c[1] - r_c[1], l_c[0] - r_c[0]))
    out, inside = {}, True
    for name, (a, b) in (("left", LEFT_CORNERS), ("right", RIGHT_CORNERS)):
        centre = (p[a] + p[b]) / 2
        box = span * float(np.linalg.norm(p[b] - p[a]))
        if box < 2:
            return None, None, False
        m = cv2.getRotationMatrix2D((float(centre[0]), float(centre[1])), angle, side / box)
        m[0, 2] += side / 2 - centre[0]
        m[1, 2] += side / 2 - centre[1]
        out[name] = cv2.warpAffine(image, m, (side, side), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        inv = cv2.invertAffineTransform(m)
        c = np.array([[0, 0, 1], [side, 0, 1], [0, side, 1], [side, side, 1]], float) @ inv.T
        if c[:, 0].min() < 0 or c[:, 1].min() < 0 or c[:, 0].max() > w or c[:, 1].max() > h:
            inside = False
    return out["left"], out["right"], inside


def box_iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


# ------------------------------------------------------------------ sources
@dataclass
class Clip:
    source: str
    split: str
    clip_id: str
    width: int
    height: int
    length: int
    persons: dict[int, tuple[list, np.ndarray]]  # person -> (box [x, y, w, h] or None per frame, blink flags 0/1)


class Source(Protocol):
    name: str

    def clips(self, split: str) -> Iterator[Clip]: ...

    def video(self, clip: Clip, tmp: Path) -> Path: ...


def blink_flags(blinks, length: int) -> np.ndarray:
    """1 for frames inside a labelled blink [start, end] (both included, 0-based), as MPEblink's converter."""
    flags = np.zeros(length, np.uint8)
    for start, end, *_ in blinks:
        flags[max(start, 0):min(end, length - 1) + 1] = 1
    return flags


class MPEblinkSource:
    """MPEblink.zip (Zenodo 7754768, CC BY-NC-SA 4.0): MPEblink/<split>/<id>/{video.mp4, annotation.json}."""

    name = "mpeblink"
    SPLITS = ("train", "val")

    def __init__(self, zip_path: str | Path, allow_test: bool = False):
        """allow_test=True only for the single final test run (Review gate, Manager OK 2026-12-14)."""
        self.zf = zipfile.ZipFile(zip_path)
        self.allow_test = allow_test

    def clips(self, split: str) -> Iterator[Clip]:
        if split not in self.SPLITS and not (split == "test" and self.allow_test):
            raise ValueError(f"split {split!r} refused: only {self.SPLITS} (MPEblink test is for the final report only)")
        ids = sorted({n.split("/")[2] for n in self.zf.namelist() if n.startswith(f"MPEblink/{split}/") and n.count("/") >= 3},
                     key=int)
        for vid in ids:
            a = json.loads(self.zf.read(f"MPEblink/{split}/{vid}/annotation.json"))
            persons = {int(k[6:]): (a[k]["bbox"], blink_flags(a[k]["blink"], a["length"])) for k in a if k.startswith("person")}
            yield Clip(self.name, split, vid, a["width"], a["height"], a["length"], persons)

    def video(self, clip: Clip, tmp: Path) -> Path:
        return Path(self.zf.extract(f"MPEblink/{clip.split}/{clip.clip_id}/video.mp4", tmp))


VIDEO_EXT = (".mp4", ".mov", ".avi", ".mkv", ".m4v")
UNKNOWN = 255  # blink label of unlabelled data (RLDD)


def safe_video_members(names: list[str]) -> tuple[list[str], list[str]]:
    """(video members, everything else) of a zip listing. Only video files are ever extracted; directories are
    ignored; members with absolute paths or '..' are refused (zip-slip) and reported with the rest."""
    videos, other = [], []
    for n in names:
        if n.endswith("/"):
            continue
        bad = n.startswith(("/", "\\")) or ".." in Path(n).parts or ":" in n
        (videos if not bad and Path(n).suffix.lower() in VIDEO_EXT else other).append(n)
    return videos, other


class RLDDSource:
    """One UTA-RLDD zip (e.g. Fold1_part1.zip): <fold>/<subject>/<0|5|10>.<ext>. No blink labels: blink = 255;
    the video's self-reported state (0 alert / 5 low vigilant / 10 drowsy, from the file name) is kept as `state`.
    One person per video, found on the whole frame (largest face). Only video files are extracted."""

    name = "rldd_v2"  # 2026-12-05: outputs with look_down_* / iris_v_*; old-format files stay in processed/rldd/

    def __init__(self, zip_path: str | Path):
        self.zf = zipfile.ZipFile(zip_path)
        self.videos, self.skipped = safe_video_members(self.zf.namelist())

    def clips(self, split: str = "all") -> Iterator[Clip]:
        for n in sorted(self.videos):
            p = Path(n)
            yield Clip(self.name, split, f"{p.parent.name}_{p.stem}".replace(" ", "_"), 0, 0, -1, {0: (None, None)})

    def video(self, clip: Clip, tmp: Path) -> Path:
        member = next(n for n in self.videos if f"{Path(n).parent.name}_{Path(n).stem}".replace(" ", "_") == clip.clip_id)
        return Path(self.zf.extract(member, tmp))

    @staticmethod
    def state(clip: Clip) -> int:
        s = clip.clip_id.rsplit("_", 1)[-1]
        return int(s) if s in ("0", "5", "10") else -1


def parse_tag(text: str) -> dict[int, int]:
    """Eyeblink8 / Talking Face .tag rows "frameID:blinkID:NF:LE_FC:LE_NV:RE_FC:RE_NV:F_X:..." -> {frame: blink ID}.
    Header and malformed lines are skipped. blink ID -1 = no blink; a blink = the frames sharing one blink ID >= 0
    (blinkingmatters.com/research)."""
    out: dict[int, int] = {}
    for line in text.splitlines():
        parts = line.strip().split(":")
        if len(parts) < 2:
            continue
        try:
            out[int(parts[0])] = int(parts[1])
        except ValueError:
            continue
    return out


def tag_flags(tag: dict[int, int]) -> tuple[np.ndarray, int, int]:
    """(0/1 flags indexed by 0-based video frame, frame-ID base 0 or 1, number of blinks). The base is the smallest
    frame ID in the file (1 -> IDs are 1-based)."""
    if not tag:
        raise ValueError("empty .tag")
    base = 1 if min(tag) == 1 else 0
    n = max(tag) - base + 1
    flags = np.zeros(n, np.uint8)
    for f, b in tag.items():
        if b >= 0:
            flags[f - base] = 1
    return flags, base, len({b for b in tag.values() if b >= 0})


class Eyeblink8Source:
    """eyeblink8.zip (blinkingmatters.com/research, GPL3): one person per video, frame labels in a .tag file next to
    each video. Whole-frame face (largest face), labels from the .tag. Only video files are extracted; .tag files are
    read in memory; everything else is reported, never extracted. Evaluation only (AI plan, 2026-12-12)."""

    name = "eyeblink8"

    def __init__(self, zip_path: str | Path):
        self.zf = zipfile.ZipFile(zip_path)
        names = self.zf.namelist()
        self.videos, other = safe_video_members(names)
        self.tags = [n for n in other if n.lower().endswith(".tag") and ".." not in Path(n).parts and not n.startswith(("/", "\\"))]
        self.skipped = [n for n in other if n not in self.tags]
        self.pairs: dict[str, str] = {}
        self.unpaired: list[str] = []
        for v in self.videos:
            same_dir = [t for t in self.tags if Path(t).parent == Path(v).parent]
            same_stem = [t for t in same_dir if Path(t).stem == Path(v).stem]
            pick = same_stem or (same_dir if len(same_dir) == 1 else [])
            if len(pick) == 1:
                self.pairs[v] = pick[0]
            else:
                self.unpaired.append(v)

    @staticmethod
    def clip_id(video: str) -> str:
        p = Path(video)
        return f"{p.parent.name}_{p.stem}".replace(" ", "_")

    def labels(self, video: str) -> tuple[np.ndarray, int, int]:
        return tag_flags(parse_tag(self.zf.read(self.pairs[video]).decode("utf-8", "replace")))

    def clips(self, split: str = "val") -> Iterator[Clip]:
        if split != "val":
            raise ValueError("Eyeblink8 is evaluation data: split 'val' only")
        for v in sorted(self.pairs):
            flags, _, _ = self.labels(v)
            yield Clip(self.name, split, self.clip_id(v), 0, 0, len(flags), {0: (None, flags)})

    def video(self, clip: Clip, tmp: Path) -> Path:
        member = next(v for v in self.pairs if self.clip_id(v) == clip.clip_id)
        return Path(self.zf.extract(member, tmp))


SOURCES = {"mpeblink": MPEblinkSource, "rldd": RLDDSource, "eyeblink8": Eyeblink8Source, "mebal2": None, "talkingface": None}


def jpeg_pack(crops: list[np.ndarray], quality: int = 85) -> tuple[np.ndarray, np.ndarray]:
    """RGB crops -> (all JPEG bytes as one uint8 array, offsets int64 of length N+1); crop i = bytes[off[i]:off[i+1]]."""
    import cv2

    blobs = []
    for c in crops:
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(c, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality])
        blobs.append(buf.reshape(-1) if ok else np.zeros(0, np.uint8))
    off = np.zeros(len(blobs) + 1, np.int64)
    off[1:] = np.cumsum([len(b) for b in blobs])
    return (np.concatenate(blobs) if blobs else np.zeros(0, np.uint8)), off


def jpeg_unpack(data: np.ndarray, off: np.ndarray, i: int) -> np.ndarray:
    import cv2

    return cv2.cvtColor(cv2.imdecode(data[off[i]:off[i + 1]], cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


# ------------------------------------------------------------------ extraction (needs mediapipe + cv2; Colab)
def make_landmarker(model_path: str):
    from mediapipe.tasks.python import BaseOptions, vision

    opts = vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=model_path), running_mode=vision.RunningMode.IMAGE, num_faces=2,
        output_face_blendshapes=True, output_facial_transformation_matrixes=True)
    return vision.FaceLandmarker.create_from_options(opts)


def _match_face(rgb, box_xyxy, landmarker):
    """MediaPipe on a padded square around the labelled face; the detected face with the highest box IoU."""
    import mediapipe as mp

    H, W = rgb.shape[:2]
    x0, y0, x1, y1 = box_xyxy
    cx, cy, side = (x0 + x1) / 2, (y0 + y1) / 2, max(x1 - x0, y1 - y0) * FACE_PAD
    cx0, cy0 = int(max(0, cx - side / 2)), int(max(0, cy - side / 2))
    cx1, cy1 = int(min(W, cx + side / 2)), int(min(H, cy + side / 2))
    crop = np.ascontiguousarray(rgb[cy0:cy1, cx0:cx1])
    if crop.shape[0] < 8 or crop.shape[1] < 8:
        return None, 0.0, None, None
    res = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=crop))
    best = (None, 0.0, None, None)
    for k, face in enumerate(res.face_landmarks):
        pts = np.array([[q.x * crop.shape[1] + cx0, q.y * crop.shape[0] + cy0] for q in face])
        o = box_iou(box_xyxy, (pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max()))
        if o > best[1]:
            bs = {c.category_name: c.score for c in res.face_blendshapes[k]} if res.face_blendshapes else {}
            mat = np.asarray(res.facial_transformation_matrixes[k]) if res.facial_transformation_matrixes else None
            best = (pts, o, bs, mat)
    return best


def _largest_face(rgb, landmarker):
    """Whole-frame mode (no labelled box): the largest detected face."""
    import mediapipe as mp

    H, W = rgb.shape[:2]
    res = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
    best, area = (None, 0.0, None, None), 0.0
    for k, face in enumerate(res.face_landmarks):
        pts = np.array([[q.x * W, q.y * H] for q in face])
        a = float(np.ptp(pts[:, 0]) * np.ptp(pts[:, 1]))
        if a > area:
            bs = {c.category_name: c.score for c in res.face_blendshapes[k]} if res.face_blendshapes else {}
            mat = np.asarray(res.facial_transformation_matrixes[k]) if res.facial_transformation_matrixes else None
            best, area = (pts, 1.0, bs, mat), a
    return best


def extract_clip(clip: Clip, video_path: Path, landmarker, target_fps: float = 15.0, keep60: bool = True,
                 jpeg_quality: int | None = None) -> dict[str, np.ndarray]:
    """keep60=False drops the 60x36 crops (re-made later from the 64x64 ones); jpeg_quality stores the 64x64 crops as
    JPEG bytes (jpg_left / jpg_right + offsets) instead of raw arrays. A person whose boxes are None is searched on
    the whole frame (largest face) and its labels are UNKNOWN."""
    import cv2

    from ml.scripts.eye_crop import crop_eyes

    cap = cv2.VideoCapture(str(video_path))
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 25.0
    if clip.length <= 0:
        clip.length = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    kept = thin_indices(clip.length, fps, target_fps)
    slot_of = {int(f): i for i, f in enumerate(kept)}  # source frame -> 15 fps sample number
    keep = set(slot_of)
    cols: dict[str, list] = {k: [] for k in ("frame", "slot", "person", "blink", "status", "iou", "ear_left", "ear_right", "pitch",
                                              "yaw", "iris_px", "bs_left", "bs_right", "look_down_left", "look_down_right",
                                              "iris_v_left", "iris_v_right", "inside60", "inside64")}
    crops: dict[str, list] = {"left60": [], "right60": [], "left64": [], "right64": []}
    nan = float("nan")
    f = 0
    while True:
        ok, frame = cap.read()
        if not ok or f >= clip.length:
            break
        if f not in keep:
            f += 1
            continue
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        for person, (boxes, flags) in sorted(clip.persons.items()):
            if boxes is None:  # whole-frame mode
                pts, o, bs, mat = _largest_face(rgb, landmarker)
            else:
                box = boxes[f]
                if box is None:
                    continue
                sx, sy = rgb.shape[1] / clip.width, rgb.shape[0] / clip.height
                x, y, w, h = box
                pts, o, bs, mat = _match_face(rgb, (x * sx, y * sy, (x + w) * sx, (y + h) * sy), landmarker)
            row = dict(status=NO_FACE, ear_left=nan, ear_right=nan, pitch=nan, yaw=nan, iris_px=nan, bs_left=nan,
                       bs_right=nan, look_down_left=nan, look_down_right=nan, iris_v_left=nan, iris_v_right=nan,
                       inside60=0, inside64=0)
            c60l = c60r = np.zeros((36, 60), np.uint8)
            c64l = c64r = np.zeros((SQUARE_SIDE, SQUARE_SIDE, 3), np.uint8)
            if pts is not None and o < MIN_IOU:
                row["status"] = WRONG_FACE
            elif pts is not None:
                l60, r60, in60 = crop_eyes(rgb, pts)  # RGB patch, then gray (ITU-R 601 = PIL "L"), as in training
                l64, r64, in64 = square_eye_crops(rgb, pts)
                if l60 is None or l64 is None:
                    row["status"] = CROP_FAIL
                else:
                    c60l, c60r = cv2.cvtColor(l60, cv2.COLOR_RGB2GRAY), cv2.cvtColor(r60, cv2.COLOR_RGB2GRAY)
                    c64l, c64r = l64, r64
                    pitch, yaw = pitch_yaw(mat) if mat is not None else (nan, nan)
                    row.update(status=OK, ear_left=ear(pts, EAR_LEFT), ear_right=ear(pts, EAR_RIGHT), pitch=pitch, yaw=yaw,
                               iris_px=iris_px(pts), bs_left=float(bs.get("eyeBlinkLeft", nan)),
                               bs_right=float(bs.get("eyeBlinkRight", nan)),
                               look_down_left=float(bs.get("eyeLookDownLeft", nan)),
                               look_down_right=float(bs.get("eyeLookDownRight", nan)),
                               iris_v_left=iris_vertical(pts, LEFT_CORNERS, IRIS_LEFT_C),
                               iris_v_right=iris_vertical(pts, RIGHT_CORNERS, IRIS_RIGHT_C),
                               inside60=int(in60), inside64=int(in64))
            label = UNKNOWN if flags is None else int(flags[f])
            for k, v in (("frame", f), ("slot", slot_of[f]), ("person", person), ("blink", label), ("iou", o), *row.items()):
                cols[k].append(v)
            for k, v in (("left60", c60l), ("right60", c60r), ("left64", c64l), ("right64", c64r)):
                crops[k].append(v)
        f += 1
    cap.release()
    out = {k: np.array(v, np.float16 if k in ("iou", "ear_left", "ear_right", "pitch", "yaw", "iris_px", "bs_left", "bs_right",
                                                                "look_down_left", "look_down_right", "iris_v_left", "iris_v_right")
                       else np.int32 if k in ("frame", "slot") else np.int16 if k == "person" else np.uint8) for k, v in cols.items()}
    if keep60:
        out["left60"] = np.stack(crops["left60"]) if crops["left60"] else np.zeros((0, 36, 60), np.uint8)
        out["right60"] = np.stack(crops["right60"]) if crops["right60"] else np.zeros((0, 36, 60), np.uint8)
    if jpeg_quality is None:
        out["left64"] = np.stack(crops["left64"]) if crops["left64"] else np.zeros((0, 64, 64, 3), np.uint8)
        out["right64"] = np.stack(crops["right64"]) if crops["right64"] else np.zeros((0, 64, 64, 3), np.uint8)
    else:
        for side in ("left", "right"):
            out[f"jpg_{side}"], out[f"jpg_{side}_off"] = jpeg_pack(crops[f"{side}64"], jpeg_quality)
    out["fps"] = np.array([fps], np.float32)
    out["target_fps"] = np.array([target_fps], np.float32)
    return out


def run(source: Source, split: str, out_dir: Path, model_path: str, tmp: Path, target_fps: float = 15.0,
        max_clips: int | None = None, keep60: bool = True, jpeg_quality: int | None = None) -> int:
    """Extract every clip of one split; resumable (a finished clip's .npz is skipped). Returns clips written.
    max_clips counts clips of the split (finished ones included), so a second call with a larger value continues."""
    import os

    landmarker = make_landmarker(model_path)
    dest_dir = out_dir / source.name / split
    dest_dir.mkdir(parents=True, exist_ok=True)
    tmp.mkdir(parents=True, exist_ok=True)
    n = 0
    for i, clip in enumerate(source.clips(split)):
        if max_clips is not None and i >= max_clips:
            break
        dest = dest_dir / f"{clip.clip_id}.npz"
        if dest.exists():
            continue
        video = source.video(clip, tmp)
        try:
            out = extract_clip(clip, video, landmarker, target_fps, keep60, jpeg_quality)
        finally:
            video.unlink(missing_ok=True)  # the video never leaves the temp disk
        if hasattr(source, "state"):
            out["state"] = np.array([source.state(clip)], np.int8)
        part = dest.with_suffix(".part.npz")
        np.savez_compressed(part, **out)
        os.replace(part, dest)
        n += 1
        print(f"{split} {clip.clip_id}: {len(out['frame'])} rows, ok {(out['status'] == OK).sum()}", flush=True)
    return n


def main(argv: list[str] | None = None) -> None:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--source", choices=sorted(SOURCES), default="mpeblink")
    ap.add_argument("--zip", type=Path, required=True)
    ap.add_argument("--split", choices=("train", "val", "test", "all"), required=True, help="'all' = unlabelled sources (rldd)")
    ap.add_argument("--allow-test", action="store_true", help="MPEblink test: the single final run only (Review gate)")
    ap.add_argument("--out", type=Path, default=Path("ml/data/processed"))
    ap.add_argument("--model", required=True, help="face_landmarker.task")
    ap.add_argument("--tmp", type=Path, default=Path("/tmp/blink_v2"))
    ap.add_argument("--target-fps", type=float, default=15.0)
    ap.add_argument("--max-clips", type=int, default=None)
    ap.add_argument("--no-60", action="store_true", help="drop the 60x36 crops")
    ap.add_argument("--jpeg", type=int, default=None, help="store 64x64 crops as JPEG of this quality")
    a = ap.parse_args(argv)
    cls = SOURCES[a.source]
    if cls is None:
        raise SystemExit(f"{a.source}: no Source class yet (data not here); add one next to MPEblinkSource")
    if a.split == "test" and not (a.allow_test and cls is MPEblinkSource):
        raise SystemExit("test split: MPEblink only, and only with --allow-test (single final run)")
    src = cls(a.zip, allow_test=True) if a.split == "test" else cls(a.zip)
    run(src, a.split, a.out, a.model, a.tmp, a.target_fps, a.max_clips, not a.no_60, a.jpeg)


if __name__ == "__main__":
    main()
