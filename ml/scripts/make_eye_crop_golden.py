"""Regenerate ml/manifests/eye_crop_golden.json: reference eye patches for the Kotlin port of eye_crop.py.

The image is a formula (no real face, nothing private) so the Kotlin test can rebuild it exactly; the
four eye-corner points cover a frontal face, a 12 degree roll, small eyes and a box leaving the image.
Run from the repo root: python -m ml.scripts.make_eye_crop_golden
"""
import json

import numpy as np
from PIL import Image

from ml.scripts.eye_crop import crop_eyes

W, H = 640, 480


def image() -> np.ndarray:
    ys, xs = np.mgrid[0:H, 0:W]
    return np.stack([
        np.rint(128 + 100 * np.sin(xs / 7.0) * np.cos(ys / 9.0)),
        np.rint(128 + 90 * np.cos(xs / 11.0 + ys / 13.0)),
        np.rint(128 + 80 * np.sin((xs + ys) / 17.0)),
    ], -1).clip(0, 255).astype(np.uint8)


def points(rc, ri, li, lo) -> np.ndarray:
    p = np.zeros((478, 2))
    p[33], p[133], p[362], p[263] = rc, ri, li, lo
    return p


CASES = [
    ("frontal", points((250, 220), (300, 222), (350, 224), (400, 226))),
    ("roll_12deg", points((260, 200), (305, 210), (350, 219), (395, 229))),
    ("small_eyes", points((300, 240), (315, 240), (330, 240), (345, 240))),
    ("near_edge", points((5, 20), (40, 20), (70, 20), (110, 20))),
]


def main() -> None:
    img = image()
    gray = lambda a: np.asarray(Image.fromarray(a, "RGB").convert("L")).astype(int).reshape(-1).tolist()  # noqa: E731
    out = {
        "image": {"width": W, "height": H, "formula": "R=rint(128+100*sin(x/7)*cos(y/9)), G=rint(128+90*cos(x/11+y/13)), "
                  "B=rint(128+80*sin((x+y)/17)), each clipped to 0..255; x=column, y=row"},
        "gray": "PIL convert('L') of the RGB patch (ITU-R 601-2: L = R*299/1000 + G*587/1000 + B*114/1000)",
        "crop": "ml/scripts/eye_crop.py crop_eyes (affine warp, OpenCV bicubic, border 0)",
        "cases": [],
    }
    for name, p in CASES:
        left, right, inside = crop_eyes(img, p)
        out["cases"].append({"name": name, "points": {str(i): [float(p[i][0]), float(p[i][1])] for i in (33, 133, 362, 263)},
                             "inside": bool(inside), "left_gray_60x36": gray(left), "right_gray_60x36": gray(right)})
    with open("ml/manifests/eye_crop_golden.json", "w") as f:
        json.dump(out, f)


if __name__ == "__main__":
    main()
