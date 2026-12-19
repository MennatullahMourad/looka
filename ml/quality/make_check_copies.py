"""Make darkened and blurred copies of photos for a quick sanity check of the quality rules.

Copies go to an output folder that MUST be under ml/data/ (gitignored); never commit them.
Synthetic darkening has no sensor noise or auto-exposure, so this is a sanity check only,
not a substitute for real dark / blurry photos.

    D:\\looka-venv\\Scripts\\python -m ml.quality.make_check_copies ml/data/iris_photos/brother ml/data/quality_check
"""
from __future__ import annotations

import os
import sys

import cv2
import numpy as np

DARK_FACTOR = 0.25   # brightness x 0.25 (choice, not tuned)
BLUR_KSIZE = 15      # Gaussian kernel 15 px (choice, not tuned)


def main(src: str, dst: str) -> None:
    if "ml/data/" not in os.path.abspath(dst).replace("\\", "/") + "/":
        raise SystemExit("output folder must be under ml/data/ (gitignored)")
    os.makedirs(dst, exist_ok=True)
    for name in sorted(os.listdir(src)):
        img = cv2.imdecode(np.fromfile(os.path.join(src, name), dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            continue
        stem = name.split(".")[0]
        variants = {
            "normal": img,
            "dark": (img.astype(np.float32) * DARK_FACTOR).astype(np.uint8),
            "blur": cv2.GaussianBlur(img, (BLUR_KSIZE, BLUR_KSIZE), 0),
        }
        for kind, out in variants.items():
            ok, buf = cv2.imencode(".jpg", out)
            if ok:
                buf.tofile(os.path.join(dst, f"{stem}_{kind}.jpg"))
    print("copies written to", dst)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
