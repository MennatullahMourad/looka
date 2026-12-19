r"""quality-002 runner: measure ml/quality/rules.py on hand-labelled photos.

Prints one markdown row per photo (whole-frame brightness, eye-region
Laplacian blur_var, check_quality result) and min-max per label.
Thresholds are read from rules.py as they are; nothing is tuned here.

Usage (from anywhere):
    python run_quality_real.py <repo_root> <face_landmarker.task> <photo_root>
where <photo_root> has sub-folders ok/, dark/, blurry/.

Windows note: MediaPipe cannot open paths with Arabic characters on
Shaimaa's laptop (FileNotFoundError on C:\Users\<Arabic name>\...). Pass
the 8.3 short path C:\Users\96AC~1\... for repo, model and photos.

The quality-002 photos (ml/data/quality_check_real/brother/, one adult,
WhatsApp-compressed) are local only and NOT in git, so the run is not
reproducible without them.
"""
import sys, os, glob
sys.path.insert(0, sys.argv[1])
from ml.distance import iris_px as ip
from ml.quality import rules as q
model, root = sys.argv[2], sys.argv[3]
print("DARK_MEAN", q.DARK_MEAN, "BLUR_VAR", q.BLUR_VAR)
print("| file | my label | size | brightness | blur_var (eye) | check_quality | reason |\n|---|---|---|---|---|---|---|")
stats = {}
for label in ("ok", "dark", "blurry"):
    for path in sorted(glob.glob(os.path.join(root, label, "*"))):
        gray = q.load_gray(path)
        lms, w, h = ip.detect_landmarks(path, model)
        b = q.mean_brightness(gray)
        bv = None
        if lms:  # blur_var measured even when check_quality stops earlier
            crop = q.eye_region(gray, lms, w, h)
            bv = q.laplacian_var(crop) if crop is not None else None
        r = q.check_quality(gray, lms)
        name = os.path.basename(path).replace("WhatsApp Image 2026-11-04 at ", "")
        bvs = f"{bv:.1f}" if bv is not None else "- (no face)"
        print(f"| {name} | {label} | {w}x{h} | {b:.1f} | {bvs} | {r['reliable']} | {r['reason']} |")
        stats.setdefault(label, {"b": [], "bv": []})
        stats[label]["b"].append(b)
        if bv is not None: stats[label]["bv"].append(bv)
print("\n| label | n | brightness min–max | blur_var min–max (n with face) |\n|---|---|---|---|")
for k, s in stats.items():
    bv = f"{min(s['bv']):.1f}–{max(s['bv']):.1f} (n={len(s['bv'])})" if s["bv"] else "- (n=0)"
    print(f"| {k} | {len(s['b'])} | {min(s['b']):.1f}–{max(s['b']):.1f} | {bv} |")
