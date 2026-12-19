r"""dist-003 step 3: YOLO face box width per photo (offline comparison only; never in the app).

Standalone on purpose: run in the separate YOLO venv with `python -I` (no repo imports), e.g.
    D:\looka-yolo-venv\Scripts\python -I ml\distance\yolo_face_widths.py --config ml/distance/dist003_config.json

Before anything else it: refuses if the config's yolo fields are null, checks the installed
ultralytics version and the weights sha256 against the config, sets env YOLO_OFFLINE=1 /
YOLO_AUTOINSTALL=false, then settings.update({"sync": False}).
predict(save=False, verbose=False, device="cpu"); the photo is decoded in memory only.
Output: ml/data/dist003/yolo_boxes.csv  (photo_id, sha256, img_w, img_h, n_boxes, box_w_px, conf) -- numbers only.

Licence: Ultralytics AGPL-3.0; face weights trained on WIDER FACE (non-commercial). Offline in ml/distance only.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import sys

_NAME = re.compile(r"^d(\d+)_(\d+)", re.IGNORECASE)
PHOTO_EXTS = (".jpg", ".jpeg", ".png")
REQUIRED = ("version", "weights_file", "weights_sha256")


def photo_id(person: str, filename: str) -> str | None:
    """Same ids as ml/distance/face_measures.photo_id ('child_d30_1'); None for other names."""
    m = _NAME.match(os.path.basename(filename))
    return f"{person}_d{int(m.group(1))}_{int(m.group(2))}" if m else None


def list_photos(folder: str) -> list[str]:
    return sorted(os.path.join(folder, f) for f in os.listdir(folder)
                  if f.lower().endswith(PHOTO_EXTS) and _NAME.match(f))


def pick_box(boxes: list[tuple[float, float]], conf_min: float) -> tuple[int, float | None, float | None]:
    """boxes: (width_px, conf). Returns (n boxes >= conf_min, width of the best, its conf)."""
    kept = [b for b in boxes if b[1] >= conf_min]
    if not kept:
        return 0, None, None
    w, c = max(kept, key=lambda b: b[1])
    return len(kept), w, c


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def under_ml_data(path: str) -> bool:
    """True if path is inside an ml/data/ folder (gitignored)."""
    return "/ml/data/" in os.path.abspath(path).replace("\\", "/")


def yolo_config_problems(y: dict) -> list[str]:
    return [f"yolo.{k} is null" for k in REQUIRED if not y.get(k)]


def main(argv=None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="YOLO face box widths (dist-003, numbers only)")
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", default="ml/data/dist003/yolo_boxes.csv")
    args = ap.parse_args(argv)
    with open(args.config, encoding="utf-8") as f:
        cfg = json.load(f)
    y = cfg["yolo"]
    problems = yolo_config_problems(y)
    if problems:
        print("STOP:", "; ".join(problems))
        return 1
    if not under_ml_data(args.out):
        print("STOP: output must be under ml/data/ (gitignored)")
        return 1

    weights_path = y["weights_file"]
    with open(weights_path, "rb") as f:
        if sha256_bytes(f.read()) != y["weights_sha256"]:
            print("STOP: weights sha256 differs from the config")
            return 1

    os.environ["YOLO_OFFLINE"] = "1"
    os.environ["YOLO_AUTOINSTALL"] = "false"
    import ultralytics
    from ultralytics import settings
    settings.update({"sync": False})
    from ultralytics.utils import ONLINE, SETTINGS
    if SETTINGS["sync"] or ONLINE or SETTINGS.get("api_key"):
        print("STOP: ultralytics sync / online / api_key not off")
        return 1
    if ultralytics.__version__ != y["version"]:
        print(f"STOP: ultralytics {ultralytics.__version__} installed, config says {y['version']}")
        return 1
    from ultralytics import YOLO
    import cv2
    import numpy as np

    model = YOLO(weights_path)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    n_rows = 0
    with open(args.out, "w", newline="", encoding="utf-8") as out:
        wr = csv.writer(out)
        wr.writerow(["photo_id", "sha256", "img_w", "img_h", "n_boxes", "box_w_px", "conf"])
        for person, p in cfg["persons"].items():
            for path in list_photos(p["dir"]):
                with open(path, "rb") as f:
                    data = f.read()
                img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                h, w = img.shape[:2]
                res = model.predict(source=img, conf=y["conf"], imgsz=y["imgsz"], save=False,
                                    verbose=False, device="cpu")[0]
                boxes = [(float(b[2]), float(c)) for b, c in zip(res.boxes.xywh.tolist(), res.boxes.conf.tolist())]
                n, bw, bc = pick_box(boxes, y["conf"])
                wr.writerow([photo_id(person, path), sha256_bytes(data), w, h, n,
                             "" if bw is None else f"{bw:.3f}", "" if bc is None else f"{bc:.4f}"])
                del img, data
                n_rows += 1
    print(f"wrote {n_rows} rows (numbers only) to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
