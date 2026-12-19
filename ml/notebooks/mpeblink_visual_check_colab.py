"""LOOKA - look at MPEblink eye patches with their labels (paste this whole file into ONE new Colab cell).

Why: our CNN and MediaPipe are both barely above chance on MPEblink val (cmp-001). Before training on
MPEblink we check with our own eyes that a "blink" patch shows a closing eye and an "open" patch an
open one, and how small / blurry the patches are.

Shows (nothing is saved or uploaded; the images stay in this Colab output):
  1. 20 random "blink" rows and 20 random "open" rows from VAL (status 0), each as left | right patch,
     with the blendshape score and the smaller eye-box width in source pixels;
  2. 4 blink EVENTS frame by frame (3 frames before -> 3 frames after), to see whether the labelled
     frames are the closed ones (timing).
Only val is used; MPEblink test stays untouched. Fixed seed -> the same rows every time.
"""
from __future__ import annotations

import numpy as np

SEED = 0
N_PER_CLASS = 20
N_EVENTS = 4
DRIVE = "/content/drive/MyDrive/looka/mpeblink_processed/frames/val"


def pick_rows(files_rows: list[tuple[str, np.ndarray, np.ndarray]], want: int, label: int, rng) -> list[tuple[str, int]]:
    """files_rows: (file, status, blink) per clip. Returns `want` (file, row) pairs with status 0 and blink == label."""
    pool = [(f, int(i)) for f, st, bl in files_rows for i in np.flatnonzero((st == 0) & (bl == label))]
    if not pool:
        return []
    idx = rng.choice(len(pool), size=min(want, len(pool)), replace=False)
    return [pool[i] for i in sorted(idx)]


def event_windows(person: np.ndarray, frame: np.ndarray, blink: np.ndarray, status: np.ndarray, before: int = 3, after: int = 3):
    """For each blink event of each person: the row indices of frames start-before .. end+after (None where
    the row is missing or MediaPipe found no face). Events = runs of consecutive blink frames."""
    out = []
    for p in np.unique(person):
        rows = np.flatnonzero(person == p)
        rows = rows[np.argsort(frame[rows])]
        by_frame = {int(frame[r]): int(r) for r in rows}
        f_sorted = [int(frame[r]) for r in rows]
        i = 0
        while i < len(f_sorted):
            r = by_frame[f_sorted[i]]
            if blink[r] == 1:
                start = f_sorted[i]
                end = start
                while end + 1 in by_frame and blink[by_frame[end + 1]] == 1:
                    end += 1
                window = []
                for f in range(start - before, end + after + 1):
                    rr = by_frame.get(f)
                    window.append((f, None if rr is None or status[rr] != 0 else rr, f in range(start, end + 1)))
                out.append(window)
                i = f_sorted.index(end) + 1 if end in f_sorted else i + 1
            else:
                i += 1
    return out


def main() -> None:
    from pathlib import Path

    import matplotlib.pyplot as plt
    from google.colab import drive

    drive.mount("/content/drive")
    rng = np.random.default_rng(SEED)
    files = sorted(Path(DRIVE).glob("*.npz"))
    meta = []
    for fp in files:
        with np.load(fp) as z:
            meta.append((str(fp), z["status"].copy(), z["blink"].copy()))
    print(len(files), "val clips")

    def show_rows(pairs, title):
        fig, axes = plt.subplots(4, 5, figsize=(15, 7))
        fig.suptitle(title)
        for ax, (f, i) in zip(axes.ravel(), pairs):
            with np.load(f) as z:
                k = z["img"][i]
                both = np.concatenate([z["left"][k], np.full((36, 2, 3), 255, np.uint8), z["right"][k]], axis=1)
                bs = (float(z["bs_blink_left"][i]) + float(z["bs_blink_right"][i])) / 2
                ew = min(float(z["eye_w_left"][i]), float(z["eye_w_right"][i]))
            ax.imshow(both)
            ax.set_title(f"{Path(f).stem} f{int(np.load(f)['frame'][i])}\nbs {bs:.2f} · eye {ew:.0f}px", fontsize=8)
            ax.axis("off")
        plt.tight_layout()
        plt.show()

    show_rows(pick_rows(meta, N_PER_CLASS, 1, rng), "labelled BLINK (left | right eye)")
    show_rows(pick_rows(meta, N_PER_CLASS, 0, rng), "labelled OPEN (left | right eye)")

    # blink events frame by frame
    shown = 0
    for fi in rng.permutation(len(files)):
        if shown >= N_EVENTS:
            break
        with np.load(files[fi]) as z:
            wins = event_windows(z["person"], z["frame"], z["blink"], z["status"])
            if not wins:
                continue
            win = wins[int(rng.integers(len(wins)))]
            fig, axes = plt.subplots(1, len(win), figsize=(1.6 * len(win), 1.6))
            fig.suptitle(f"{files[fi].stem}: one blink event (red = labelled blink)", fontsize=9)
            for ax, (f, r, is_blink) in zip(np.atleast_1d(axes), win):
                if r is None:
                    ax.text(0.5, 0.5, "no face", ha="center", va="center", fontsize=7)
                else:
                    ax.imshow(z["left"][z["img"][r]])
                ax.set_title(f"f{f}", fontsize=7, color="red" if is_blink else "black")
                ax.axis("off")
            plt.show()
            shown += 1
    print("Look: do BLINK patches show (half-)closed eyes and OPEN patches open eyes? Are blink events on the closed frames?")


if __name__ == "__main__":
    main()
