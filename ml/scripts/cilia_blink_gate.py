"""Cilia gate: are there usable blink events for >= 20 typically developing (TD) children?

Data: Cilia et al. 2022, "Eye-Tracking Dataset to Support the Research on Autism Spectrum
Disorder", Figshare 10.6084/m9.figshare.20113592 (CC BY 4.0), extracted to ml/data/raw/cilia/.
SMI BeGaze sample export: one row per sample, 25 CSVs (one per experiment), 8 column layouts.

What the files actually contain (checked, differs from the task wording):
- time column is `RecordingTime [ms]` (no `Timestamp`); category columns are `Category Right` /
  `Category Left` (no `Eye Movement Category`); 8.csv and 13.csv have the right eye only, so blink
  events use `Category Right`.
- children: `Participant` column = `ParticipantID` in `Metadata_Participants.csv` (no `Participants.csv`).

Blink event = run of consecutive `Category Right == Blink` samples of one child in one trial
(time order); onset = first Blink sample, duration = until the first sample after the run.
A child's trial is cut into segments at time gaps > 1 s (separate recordings share trial names);
a segment already seen in an earlier file (same child, start, end) is not counted again
(8.csv and 11.csv hold the same samples). Nothing is tuned to match published blink rates.

Usage:  python ml/scripts/cilia_blink_gate.py [--data DIR]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_DATA = Path(__file__).resolve().parents[1] / "data" / "raw" / "cilia" / "Eye-Tracking Dataset"
SEGMENT_GAP_MS = 1000    # longer step = new segment (recording boundary)
SHORT_MS, LONG_MS = 50, 500
MIN_MINUTES, MIN_EVENTS, MIN_CHILDREN = 3, 20, 20
TIME, CAT, IDX = "RecordingTime [ms]", "Category Right", "Index Right"


# ---- shared loading / segmenting helpers (also used by cilia_clean_rates.py) ----
def load_meta(data):
    return pd.read_csv(data / "Metadata_Participants.csv").set_index("ParticipantID")


def recording_files(data):
    return sorted((data / "Eye-tracking Output").glob("*.csv"), key=lambda p: int(p.stem))


def read_recording(path):
    return pd.read_csv(path, low_memory=False, dtype={"Participant": str})


def sample_steps(df):
    """Time steps between consecutive samples of the same child and trial (for the sampling rate)."""
    return df.sort_values(["Participant", "Trial", TIME]).groupby(["Participant", "Trial"])[TIME].diff().dropna()


def child_trials(df, meta):
    """Yield (child id, times, is_blink) per child and trial, time-sorted; children not in the metadata skipped."""
    pid = pd.to_numeric(df["Participant"], errors="coerce")
    df = df.assign(pid=pid)[pid.isin(meta.index)]
    for p, part in df.groupby("pid"):
        for _, trial in part.groupby("Trial"):
            trial = trial.sort_values(TIME)
            if len(trial) >= 2:
                yield int(p), trial[TIME].to_numpy(), (trial[CAT] == "Blink").to_numpy()


def segment_bounds(t):
    """(start, stop) index pairs of the segments of one trial, cut at steps > SEGMENT_GAP_MS."""
    cut = np.flatnonzero(np.diff(t) > SEGMENT_GAP_MS) + 1
    return [(a, z) for a, z in zip([0, *cut], [*cut, len(t)]) if z - a >= 2]


def untagged_gaps(d, b, med):
    """Mask over steps d: gaps > 3 × median step (≤ segment gap) with no Blink sample on either side."""
    return (d > 3 * med) & (d <= SEGMENT_GAP_MS) & ~b[:-1] & ~b[1:]


class SegmentDedup:
    """Counts each segment once across files (8.csv and 11.csv hold the same samples)."""

    def __init__(self):
        self.seen, self.segments, self.duplicates = set(), 0, 0

    def is_new(self, pid, t):
        self.segments += 1
        key = (pid, round(t[0]), round(t[-1]))
        if key in self.seen:
            self.duplicates += 1
            return False
        self.seen.add(key)
        return True


def blink_run_spans(t, is_blink):
    """(first index, last index, onset_ms, end_ms) of runs of consecutive Blink samples in one segment;
    end = first sample after the run (or last sample + median step at the segment end)."""
    runs, n, i = [], len(t), 0
    step = np.median(np.diff(t)) if n > 1 else 0
    while i < n:
        if not is_blink[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and is_blink[j + 1]:
            j += 1
        end = t[j + 1] if j + 1 < n else t[j] + step
        runs.append((i, j, t[i], end))
        i = j + 1
    return runs


def blink_runs(t, is_blink):
    """(onset_ms, duration_ms) of runs of consecutive Blink samples in one time-sorted segment."""
    return [(onset, end - onset) for _, _, onset, end in blink_run_spans(t, is_blink)]


def pupil_checks(df, is_blink):
    """Signals on Blink rows: pupil 0/NaN, pupil value held from the previous row, gaze point 0."""
    out = {}
    pupil = next((c for c in ("Pupil Diameter Right [mm]", "Pupil Size Right X [px]") if c in df.columns), None)
    if pupil:
        p = pd.to_numeric(df[pupil], errors="coerce")
        held = p.eq(p.shift()) & is_blink.shift(fill_value=False)
        b = is_blink.to_numpy()
        out["pupil_col"] = pupil
        out["pupil_0_or_nan"] = int(((p == 0) | p.isna())[b].sum())
        out["pupil_held"] = int(held[b].sum())
        nb = (df[CAT] == "Fixation").to_numpy()
        out["fix_pupil_0_or_nan"] = float(((p == 0) | p.isna())[nb].mean()) if nb.any() else float("nan")
    gaze = pd.to_numeric(df["Point of Regard Right X [px]"], errors="coerce")
    out["gaze_0"] = int((gaze.abs() < 0.01)[is_blink.to_numpy()].sum())
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    args = parser.parse_args()

    meta = load_meta(args.data)
    print(f"Metadata_Participants.csv: {len(meta)} children {meta['Class'].value_counts().to_dict()}, "
          f"age {meta['Age'].min()}–{meta['Age'].max()} y\n")

    dedup = SegmentDedup()
    per_rec = []      # one row per (file, child) with unique data
    events = []       # (child, duration_ms)
    totals = dict(rows=0, blink_rows=0, gaps=0, gap_ms=0.0, gaps_no_blink=0, gap_no_blink_ms=0.0,
                  pupil_0_or_nan=0, pupil_held=0, gaze_0=0, blink_rows_pupil=0)
    unknown_ids = set()

    for path in recording_files(args.data):
        exp = int(path.stem)
        df = read_recording(path)
        is_blink = df[CAT] == "Blink"
        steps = sample_steps(df)
        med = steps.median()
        print(f"=== {path.name}: {len(df):,} rows, {len(df.columns)} columns, sampling step median {med:.1f} ms "
              f"(≈ {1000 / med:.0f} Hz; 5–95 %: {steps.quantile(.05):.1f}–{steps.quantile(.95):.1f} ms)")
        print("  columns: " + ", ".join(df.columns[1:]))
        print(f"  {CAT}: {df[CAT].value_counts().to_dict()}")
        if "Category Left" in df.columns:
            print(f"  Category Left: {df['Category Left'].value_counts().to_dict()}")
        pc = pupil_checks(df, is_blink)
        print(f"  Blink rows (right): {int(is_blink.sum()):,} | gaze point = 0 on {pc['gaze_0']:,}" +
              (f" | {pc['pupil_col']}: 0/NaN on {pc['pupil_0_or_nan']:,}, same value as previous row on "
               f"{pc['pupil_held']:,} (Fixation rows with 0/NaN: {100 * pc['fix_pupil_0_or_nan']:.2f} %)"
               if "pupil_col" in pc else " | no pupil column"))
        totals["rows"] += len(df)
        totals["blink_rows"] += int(is_blink.sum())
        totals["gaze_0"] += pc["gaze_0"]
        if "pupil_col" in pc:
            totals["blink_rows_pupil"] += int(is_blink.sum())
            totals["pupil_0_or_nan"] += pc["pupil_0_or_nan"]
            totals["pupil_held"] += pc["pupil_held"]

        pid_num = pd.to_numeric(df["Participant"], errors="coerce")
        unknown_ids |= set(df.loc[~pid_num.isin(meta.index), "Participant"].dropna().unique())
        rec = {}          # child -> [minutes, events] in this file
        for pid, t, b in child_trials(df, meta):
            d = np.diff(t)
            # gaps between samples (> 3 × median step, < segment gap); untagged = no Blink on either side
            gap = (d > 3 * med) & (d <= SEGMENT_GAP_MS)
            no_blink = untagged_gaps(d, b, med)
            totals["gaps"] += int(gap.sum())
            totals["gap_ms"] += float(d[gap].sum())
            totals["gaps_no_blink"] += int(no_blink.sum())
            totals["gap_no_blink_ms"] += float(d[no_blink].sum())
            for a, z in segment_bounds(t):
                if not dedup.is_new(pid, t[a:z]):
                    continue
                runs = blink_runs(t[a:z], b[a:z])
                acc = rec.setdefault(pid, [0.0, 0])
                acc[0] += (t[z - 1] - t[a]) / 60000
                acc[1] += len(runs)
                events += [(pid, dur) for _, dur in runs]
        per_rec += [dict(pid=pid, exp=exp, minutes=m, events=n) for pid, (m, n) in rec.items() if m > 0]
        print()

    print("=" * 100)
    print(f"all files: {totals['rows']:,} rows, {totals['blink_rows']:,} Blink rows (right eye)")
    print(f"participant values not in the metadata (ignored): {sorted(unknown_ids)}")
    print(f"segments (split at gaps > {SEGMENT_GAP_MS} ms): {dedup.segments:,}; already counted in an earlier "
          f"file and skipped: {dedup.duplicates:,}")
    print("\nIs 'Blink' a blink or tracking loss?")
    print(f"  gaze point = 0 on {totals['gaze_0']:,} of {totals['blink_rows']:,} Blink rows "
          f"({100 * totals['gaze_0'] / totals['blink_rows']:.1f} %) -> the tracker had no gaze on those samples")
    print(f"  files with a pupil column: {totals['blink_rows_pupil']:,} Blink rows; pupil 0/NaN on "
          f"{totals['pupil_0_or_nan']:,} ({100 * totals['pupil_0_or_nan'] / max(totals['blink_rows_pupil'], 1):.1f} %), "
          f"pupil value repeated from the previous row on {totals['pupil_held']:,} "
          f"({100 * totals['pupil_held'] / max(totals['blink_rows_pupil'], 1):.1f} %)")
    print(f"  time gaps (> 3 × median step, ≤ {SEGMENT_GAP_MS} ms): {totals['gaps']:,} ({totals['gap_ms'] / 60000:.1f} min); "
          f"of these with no Blink row on either side: {totals['gaps_no_blink']:,} ({totals['gap_no_blink_ms'] / 60000:.1f} min)")

    rec = pd.DataFrame(per_rec)
    ev = pd.DataFrame(events, columns=["pid", "dur"])
    child = rec.groupby("pid").agg(recordings=("exp", "nunique"), minutes=("minutes", "sum"), events=("events", "sum"))
    dur = ev.groupby("pid")["dur"].agg(median_ms="median",
                                       short=lambda s: (s < SHORT_MS).mean(), long=lambda s: (s > LONG_MS).mean())
    child = child.join(dur).join(meta[["Class", "Age"]])
    child["blinks_per_min"] = child["events"] / child["minutes"]
    child = child.sort_values(["Class", "Age"])

    print("\nper child (unique segments; blinks/min = blink events / minutes):")
    print(f"{'id':>4s} {'group':5s} {'age':>5s} {'recs':>4s} {'min':>6s} {'events':>6s} {'bl/min':>6s} "
          f"{'med ms':>6s} {'<50ms':>6s} {'>500ms':>6s}")
    for pid, r in child.iterrows():
        print(f"{pid:4d} {r.Class:5s} {r.Age:5.1f} {r.recordings:4d} {r.minutes:6.2f} {r.events:6d} "
              f"{r.blinks_per_min:6.1f} {r.median_ms:6.0f} {100 * r.short:5.1f}% {100 * r.long:5.1f}%")
    missing = sorted(set(meta.index) - set(child.index))
    print(f"children in metadata with no recording: {missing or 'none'}")

    td = child[child["Class"] == "TD"]
    usable = td[(td["minutes"] >= MIN_MINUTES) & (td["events"] >= MIN_EVENTS)]
    r = usable["blinks_per_min"]
    q1, q3 = r.quantile([.25, .75])
    print("\n" + "=" * 100)
    print(f"GATE (TD only): TD children with data {len(td)} / {int((meta['Class'] == 'TD').sum())}")
    print(f"  >= {MIN_MINUTES} min: {(td['minutes'] >= MIN_MINUTES).sum()}   >= {MIN_EVENTS} blink events: "
          f"{(td['events'] >= MIN_EVENTS).sum()}   both (usable): {len(usable)}")
    print(f"  usable TD blinks/min: mean {r.mean():.2f}  SD {r.std(ddof=1):.2f}  median {r.median():.2f}  "
          f"IQR {q1:.2f}–{q3:.2f} ({q3 - q1:.2f})  min {r.min():.2f}  max {r.max():.2f}")
    print(f"  usable TD: minutes per child median {usable['minutes'].median():.2f} (min {usable['minutes'].min():.2f}, "
          f"max {usable['minutes'].max():.2f}); age {usable['Age'].min()}–{usable['Age'].max()} y")
    ev_td = ev[ev["pid"].isin(usable.index)]["dur"]
    print(f"  usable TD blink durations: n={len(ev_td)}, median {ev_td.median():.0f} ms, < {SHORT_MS} ms "
          f"{100 * (ev_td < SHORT_MS).mean():.1f} %, > {LONG_MS} ms {100 * (ev_td > LONG_MS).mean():.1f} %")
    print(f"  RESULT: {'PASS' if len(usable) >= MIN_CHILDREN else 'FAIL'} "
          f"({len(usable)} usable TD children; PASS needs >= {MIN_CHILDREN})")


if __name__ == "__main__":
    main()
