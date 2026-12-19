"""Count RT-BENE frames, subjects and open/blink ratio per official split.

Reads rt_bene_subjects.csv (official split) and the per-subject label CSVs.
One label row = one frame; each frame has a left and a right eye patch in the tar.
Label 0.5 (uncertain) is dropped. Nothing is extracted to disk.

Usage:  python ml/scripts/rt_bene_stats.py [--data DIR] [--count-tars]
"""
import argparse
import csv
import tarfile
from collections import Counter, defaultdict
from pathlib import Path

DEFAULT_DATA = Path(__file__).resolve().parents[1] / "data" / "raw" / "rt_bene"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--count-tars", action="store_true", help="also count PNGs per eye in each tar")
    args = parser.parse_args()

    # columns: index, labels_csv, left_dir, right_dir, split, fold
    with open(args.data / "rt_bene_subjects.csv", newline="") as fh:
        subjects = [row for row in csv.reader(fh) if row]

    per_split = defaultdict(Counter)
    folds = defaultdict(list)
    print("subject  split       fold  rows   open   blink  0.5   " + ("left_png right_png" if args.count_tars else ""))
    for _, labels_csv, _, _, split, fold in subjects:
        sid = labels_csv.split("_")[0]
        with open(args.data / labels_csv, newline="") as fh:
            labels = Counter(float(r[1]) for r in csv.reader(fh) if r)
        extra = ""
        if args.count_tars:
            with tarfile.open(args.data / f"{sid}_noglasses_eyes.tar") as tar:
                names = [m.name for m in tar.getmembers() if m.name.endswith(".png")]
            extra = f"{sum('/left/' in n for n in names):8d} {sum('/right/' in n for n in names):9d}"
        print(f"{sid:8s} {split:11s} {fold:>4s} {sum(labels.values()):6d} {labels[0.0]:6d} {labels[1.0]:6d} {labels[0.5]:5d} {extra}")
        c = per_split[split]
        c["subjects"] += 1
        c["rows"] += sum(labels.values())
        c["open"] += labels[0.0]
        c["blink"] += labels[1.0]
        c["uncertain"] += labels[0.5]
        c["other"] += sum(v for k, v in labels.items() if k not in (0.0, 0.5, 1.0))
        folds[split].append(fold)

    print("\nsplit       subjects folds      rows   open   blink  0.5    kept   blink%  open:blink")
    total = Counter()
    for split, c in per_split.items():
        if split != "discarded":
            total.update(c)
        rows = [(split, c, ",".join(sorted(set(folds[split]))))]
        if split == "discarded":
            rows[0] = (split + "*", c, rows[0][2])
        for name, cc, fl in rows:
            kept = cc["open"] + cc["blink"]
            print(f"{name:11s} {cc['subjects']:8d} {fl:9s} {cc['rows']:6d} {cc['open']:6d} {cc['blink']:6d} {cc['uncertain']:5d} "
                  f"{kept:6d} {100 * cc['blink'] / kept:6.2f}  {cc['open'] / cc['blink']:.2f}:1")
    kept = total["open"] + total["blink"]
    print(f"{'used total':11s} {total['subjects']:8d} {'':9s} {total['rows']:6d} {total['open']:6d} {total['blink']:6d} "
          f"{total['uncertain']:5d} {kept:6d} {100 * total['blink'] / kept:6.2f}  {total['open'] / total['blink']:.2f}:1")
    print("* discarded = marked 'discarded' (fold -1) in the official split file; not in 'used total'.")
    if sum(c["other"] for c in per_split.values()):
        print("WARNING: labels other than 0, 0.5, 1 found")


if __name__ == "__main__":
    main()
