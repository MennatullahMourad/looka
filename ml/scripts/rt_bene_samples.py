"""Grid of RT-BENE eye patches: 4 open + 4 blink per subject, 4 subjects.

Patches are read straight from the per-subject tars (nothing extracted to disk).
Label 0.5 is skipped. Output is local only (eye images): do not commit it.

Usage:  python ml/scripts/rt_bene_samples.py [--data DIR] [--out PNG] [--seed N]
"""
import argparse
import csv
import io
import random
import tarfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "data" / "raw" / "rt_bene"
DEFAULT_OUT = ROOT / "reports" / "rt_bene_samples.png"
PER_CLASS = 4
N_SUBJECTS = 4


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    rng = random.Random(args.seed)

    # columns: index, labels_csv, left_dir, right_dir, split, fold
    with open(args.data / "rt_bene_subjects.csv", newline="") as fh:
        subjects = [row for row in csv.reader(fh) if row and row[4] != "discarded"]
    subjects = sorted(rng.sample(subjects, N_SUBJECTS), key=lambda r: r[1])

    rows = []  # one list of (image, title) per subject
    for _, labels_csv, left_dir, right_dir, split, _ in subjects:
        sid = labels_csv.split("_")[0]
        with open(args.data / labels_csv, newline="") as fh:
            labels = [(r[0], float(r[1])) for r in csv.reader(fh) if r]
        picks = []
        for value, name in ((0.0, "open"), (1.0, "blink")):
            frames = [f for f, lab in labels if lab == value]
            picks += [(f, name) for f in rng.sample(frames, PER_CLASS)]
        row = []
        with tarfile.open(args.data / f"{sid}_noglasses_eyes.tar") as tar:
            for frame, name in picks:
                # label CSV names the left patch; use left or right at random
                if rng.random() < 0.5:
                    member, eye = left_dir + frame, "L"
                else:
                    member, eye = right_dir + frame.replace("left_", "right_", 1), "R"
                img = Image.open(io.BytesIO(tar.extractfile(member).read())).convert("RGB")
                row.append((img, f"{sid} ({split[:5]}) {eye}\n{name}"))
        rows.append(row)

    fig, axes = plt.subplots(N_SUBJECTS, 2 * PER_CLASS, figsize=(2 * PER_CLASS * 1.6, N_SUBJECTS * 1.5))
    for r, row in enumerate(rows):
        for c, (img, title) in enumerate(row):
            ax = axes[r][c]
            ax.imshow(img)
            ax.set_title(title, fontsize=7, color="tab:red" if "blink" in title else "black")
            ax.axis("off")
    fig.suptitle(f"RT-BENE eye patches: {PER_CLASS} open + {PER_CLASS} blink per subject (seed {args.seed})", fontsize=10)
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=150)
    print(f"saved {args.out}")
    for row in rows:
        print("  " + ", ".join(t.replace("\n", " ") for _, t in row[:1]) + f"  size={row[0][0].size}")


if __name__ == "__main__":
    main()
