"""MRL Eye (Kaggle mirror) -> small gray patches + labels, split by SUBJECT (ml/manifests/mrl_split.json).

File name (docs/DATASETS.md, "Notes on MRL Eye"): subject_image_gender_glasses_eyeState_reflections_lighting_sensor,
e.g. s0001_01842_0_0_1_0_0_01.png. Used here:
  reflections 0 none / 1 small / 2 big  -> the quality model's target: big reflection = "reflection" (unreliable)
  glasses, eye_state, lighting, sensor  -> kept for the error analysis (not targets: IDEA.md says no glasses or
                                           open/closed heads in the quality model)
The mirror's own train/val/test folders split IMAGES and leak subjects, so they are ignored: the split is
ours (seed 42, 26 / 6 / 5 subjects). Test subjects are only loaded with --final (one time, final report).
Patches are resized to 60 x 36 (w x h), the size of the phone's eye crop, so the phone could reuse it.
MRL is near-infrared lab imagery: a model trained here may not transfer to a phone's RGB camera.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

FIELDS = ("subject", "image", "gender", "glasses", "eye_state", "reflections", "lighting", "sensor")
SPLIT_FILE = Path(__file__).resolve().parents[1] / "manifests" / "mrl_split.json"
_BOX = getattr(Image, "Resampling", Image).BOX


def parse_name(name: str) -> dict[str, str] | None:
    parts = Path(name).stem.split("_")
    if len(parts) != 8 or not parts[0].startswith("s"):
        return None
    return dict(zip(FIELDS, parts))


def subjects_of(split: str, split_file: Path = SPLIT_FILE) -> set[str]:
    d = json.loads(Path(split_file).read_text())
    return set(d["splits"][split]["subjects"])


def to_patch(path: Path, size: tuple[int, int] = (60, 36)) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("L").resize(size, _BOX), dtype=np.uint8)


def load_split(root: str | Path, split: str, *, allow_test: bool = False, size=(60, 36), max_per_subject: int | None = None,
               split_file: Path = SPLIT_FILE, log=print) -> dict[str, np.ndarray]:
    """All MRL PNGs under `root` (any folder layout) whose subject is in `split`."""
    if split == "test" and not allow_test:
        raise PermissionError("MRL test subjects are for the final report only (pass allow_test / --final)")
    keep = subjects_of(split, split_file)
    files = sorted(p for p in Path(root).rglob("*.png") if (f := parse_name(p.name)) and f["subject"] in keep)
    if max_per_subject:
        per: dict[str, int] = {}
        chosen = []
        for p in files:
            s = parse_name(p.name)["subject"]  # type: ignore[index]
            if per.get(s, 0) < max_per_subject:
                per[s] = per.get(s, 0) + 1
                chosen.append(p)
        files = chosen
    if not files:
        raise FileNotFoundError(f"no MRL images of the {split} subjects under {root}")
    meta = [parse_name(p.name) for p in files]
    x = np.empty((len(files), size[1], size[0]), np.uint8)
    for i, p in enumerate(files):
        x[i] = to_patch(p, size)
        if (i + 1) % 10000 == 0:
            log(f"  {split}: {i + 1}/{len(files)} images")
    out = {"x": x, "subject": np.array([m["subject"] for m in meta])}  # type: ignore[index]
    for k in ("glasses", "eye_state", "reflections", "lighting", "sensor"):
        out[k] = np.array([int(m[k]) for m in meta], np.int16)  # type: ignore[index]
    out["y"] = (out["reflections"] == 2).astype(np.int8)
    return out


def cache(root: str | Path, out: str | Path, splits=("train", "val"), **kw) -> Path:
    """Patches + labels of `splits` in one compressed npz (small: about 2 KB per image)."""
    data = {}
    for s in splits:
        for k, v in load_split(root, s, allow_test=(s == "test"), **kw).items():
            data[f"{s}_{k}"] = v
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **data)
    return out


def from_cache(path: str | Path, split: str) -> dict[str, np.ndarray]:
    with np.load(path) as z:
        keys = [k for k in z.files if k.startswith(split + "_")]
        if not keys:
            raise KeyError(f"{split} not in {path}")
        return {k[len(split) + 1:]: z[k] for k in keys}
