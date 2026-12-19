"""Eye-patch crop used for every LOOKA blink dataset (RT-BENE style).

RT-BENE patches were made by RT-GENE `get_eye_image_from_landmarks`
(github.com/Tobias-Fischer/rt_gene, rt_gene_core/src/rt_gene/tracker_generic.py):
  1. rotate the face so the line between the two eye centres is horizontal
     (eye centre = midpoint of the two eye corners);
  2. per eye: width = corner distance * (1 + margin_ratio), margin_ratio = 1.0,
     centred on the corner midpoint; height = width * 36 / 60;
  3. resize to 60x36 with cubic interpolation.
Here the same box is cut in one affine warp from the full frame.

Corners use MediaPipe Face Mesh indices that match the 68-point ones RT-GENE uses
(36/39 = right eye, 42/45 = left eye). "left" = the subject's left eye, as in RT-BENE.
The notebook ml/notebooks/prepare_mpeblink_colab.ipynb holds a copy - keep them in sync.
"""
import cv2
import numpy as np

PATCH_W, PATCH_H = 60, 36
MARGIN_RATIO = 1.0
RIGHT_EYE = (33, 133)  # outer, inner corner (68-pt 36, 39)
LEFT_EYE = (362, 263)  # inner, outer corner (68-pt 42, 45)


def eye_boxes(pts):
    """pts: (N, 2) landmark pixel coords. Returns roll angle (deg) and, per eye, (centre, box width)."""
    pts = np.asarray(pts, dtype=np.float64)
    r_c = (pts[RIGHT_EYE[0]] + pts[RIGHT_EYE[1]]) / 2
    l_c = (pts[LEFT_EYE[0]] + pts[LEFT_EYE[1]]) / 2
    d = l_c - r_c  # right eye is on the image left for a frontal face
    angle = np.degrees(np.arctan2(d[1], d[0]))
    rad = np.radians(-angle)
    rot = np.array([[np.cos(rad), -np.sin(rad)], [np.sin(rad), np.cos(rad)]])
    boxes = {}
    for name, (a, b) in (("left", LEFT_EYE), ("right", RIGHT_EYE)):
        centre = (pts[a] + pts[b]) / 2
        w = abs((rot @ (pts[b] - pts[a]))[0])  # corner distance along the aligned eye line
        boxes[name] = (centre, w * (1 + MARGIN_RATIO))
    return angle, boxes


def crop_eyes(image, pts):
    """image: HxWx3 uint8 (any channel order, kept as is).
    Returns (left_patch, right_patch, inside); inside=False if a box leaves the image."""
    h, w = image.shape[:2]
    angle, boxes = eye_boxes(pts)
    patches, inside = {}, True
    for name, (centre, box_w) in boxes.items():
        if box_w < 2:
            return None, None, False
        scale = PATCH_W / box_w
        m = cv2.getRotationMatrix2D((float(centre[0]), float(centre[1])), angle, scale)
        m[0, 2] += PATCH_W / 2 - centre[0]
        m[1, 2] += PATCH_H / 2 - centre[1]
        patches[name] = cv2.warpAffine(image, m, (PATCH_W, PATCH_H), flags=cv2.INTER_CUBIC,
                                       borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        # box corners back in the source image
        inv = cv2.invertAffineTransform(m)
        corners = np.array([[0, 0, 1], [PATCH_W, 0, 1], [0, PATCH_H, 1], [PATCH_W, PATCH_H, 1]], float) @ inv.T
        if corners[:, 0].min() < 0 or corners[:, 1].min() < 0 or corners[:, 0].max() > w or corners[:, 1].max() > h:
            inside = False
    return patches["left"], patches["right"], inside
