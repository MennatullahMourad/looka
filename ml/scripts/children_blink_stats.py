"""Blink statistics from two open children's datasets (reference values for the decision engine).

(a) Mendeley 10.17632/vyb5fv6ppp.1 — 45 children 6–15, spectacle-mounted eye tracker,
    one row per child: blink rate (blinks/min) and mean interblink interval over 10 min.
(b) Figshare 10.6084/m9.figshare.20113592 (Cilia et al. 2022) — SMI eye-tracking samples of
    59 children, 25 CSVs (one per experiment). Only typically-developing children (Class == TD)
    are used. Blink events = runs of the same `Index Right` with `Category Right == Blink`
    (right eye: the only eye present in all 25 files). Samples of one child in one trial are cut
    into segments at time gaps > 1 s (the same trial name can hold separate recordings far apart);
    a segment already seen in an earlier file (same child, start, end) is skipped, because some
    files repeat the same recordings (8.csv and 11.csv hold the same samples).

Both are read in place (the Cilia zip is not extracted). Nothing is written to disk.

Usage:  python ml/scripts/children_blink_stats.py [--data DIR] [--per-child]
"""
import argparse
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

DEFAULT_DATA = Path(__file__).resolve().parents[1] / "data" / "raw"
MENDELEY_FILE = "children_blink_45/DATA_S~1.XLS"
CILIA_ZIP = "cilia/Eye-Tracking Dataset.zip"
CILIA_DIR = "Eye-Tracking Dataset/"
AGE_GROUPS = [("3-5", 3, 6), ("6-8", 6, 9), ("9-12", 9, 13)]  # [lo, hi) in years
SHORT_MS, LONG_MS = 50, 500
GAP_MS = 1000           # a time step longer than this starts a new segment
MAX_PLAUSIBLE_RATE = 60  # blinks/min; above this a recording is flagged (tracking flicker)


def describe(x):
    x = np.asarray(x, dtype=float)
    return f"n={len(x):3d}  mean={x.mean():6.2f}  SD={x.std(ddof=1):6.2f}  median={np.median(x):6.2f}  min={x.min():6.2f}  max={x.max():6.2f}"


def normality(name, x):
    w, p = stats.shapiro(x)
    print(f"  {name:28s} Shapiro-Wilk W={w:.3f} p={p:.4f} -> {'not normal' if p < 0.05 else 'no evidence against normal'} "
          f"(p<0.05); skew={stats.skew(x):.2f}")


# ---------------------------------------------------------------- (a) Mendeley, 45 children
def mendeley(data):
    df = pd.read_excel(data / MENDELEY_FILE)
    rate_col = "Ten_minutes_Blinks_per_minute"
    ibi_col = "Ten_minutes_InterBlink_Interval_avg_s"
    count7_col = "Ten_minutes_minus3min_Blinks_exported"
    manual_col = "Ten_minutes_minus3min_Manual_Count_Blinks_per_minute"

    print("=" * 100)
    print(f"(a) Mendeley vyb5fv6ppp — {MENDELEY_FILE}")
    print(f"rows (children): {len(df)}   age (exact, years): {df['Exact_Age_Years.Days'].min():.2f}–"
          f"{df['Exact_Age_Years.Days'].max():.2f}   sex: {df['Sex'].value_counts().to_dict()}")
    have = df.dropna(subset=[rate_col, ibi_col])
    missing = df.loc[~df.index.isin(have.index), "ID"].tolist()
    print(f"with blink data: {len(have)}   missing: {missing}")

    # Data check: the 7-min automated count must be a whole number of blinks. A fractional value
    # means the row's blink columns are shifted, so its rate/IBI values are not trusted.
    counts = have[count7_col]
    suspect = have.loc[(counts - counts.round()).abs() > 1e-6, "ID"].tolist()
    print(f"rows with a non-integer 7-min blink count (columns look shifted): {suspect}")
    # rate x mean IBI / 60 should be about 1 if the recording has no gaps
    have = have.assign(rate_x_ibi=have[rate_col] * have[ibi_col] / 60)
    print("rate × mean IBI / 60 (≈1 when the 10 min are continuous): " + describe(have["rate_x_ibi"]))

    for label, sub in (("all with data", have), ("excluding suspect rows", have[~have["ID"].isin(suspect)])):
        rate, ibi = sub[rate_col].to_numpy(), sub[ibi_col].to_numpy()
        print(f"\n-- {label} --")
        print("  blink rate, 10 min automated (blinks/min): " + describe(rate))
        print("  mean interblink interval, 10 min (s):      " + describe(ibi))
        below = (rate < 10).sum()
        print(f"  children below 10 blinks/min: {below}/{len(rate)} = {100 * below / len(rate):.1f} %")
        normality("blink rate", rate)
        normality("interblink interval", ibi)

    manual = have[manual_col].dropna()
    print(f"\n  (check) manual count, 7 min (blinks/min): " + describe(manual))
    both = have.dropna(subset=[manual_col])
    both = both[~both["ID"].isin(suspect)]
    r, p = stats.pearsonr(both["Ten_minutes_minus3min_Blinks_per_minute"], both[manual_col])
    print(f"  automated vs manual rate, same 7 min, excluding suspect rows: n={len(both)} Pearson r={r:.3f} (p={p:.2g})")


# ---------------------------------------------------------------- (b) Cilia, TD children
def segments(trial):
    """Split one child's samples of one trial (sorted by time) at gaps > GAP_MS."""
    t = trial["RecordingTime [ms]"].to_numpy()
    cuts = np.flatnonzero(np.diff(t) > GAP_MS) + 1
    bounds = [0, *cuts, len(t)]
    return [trial.iloc[a:b] for a, b in zip(bounds[:-1], bounds[1:]) if b - a >= 2]


def blink_events(seg):
    """Blink events of one segment: list of durations in ms."""
    t = seg["RecordingTime [ms]"].to_numpy()
    is_blink = (seg["Category Right"] == "Blink").to_numpy()
    idx = seg["Index Right"].to_numpy()
    step = np.median(np.diff(t))
    out = []
    i, n = 0, len(t)
    while i < n:
        if not is_blink[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and is_blink[j + 1] and idx[j + 1] == idx[i]:
            j += 1
        # start = first blink sample, end = first sample after the event (or last + median step)
        end = t[j + 1] if j + 1 < n else t[j] + step
        out.append(end - t[i])
        i = j + 1
    return out


def cilia(data, per_child):
    z = zipfile.ZipFile(data / CILIA_ZIP)
    meta = pd.read_csv(z.open(CILIA_DIR + "Metadata_Participants.csv"))
    td = meta[meta["Class"] == "TD"].set_index("ParticipantID")
    print("\n" + "=" * 100)
    print(f"(b) Cilia/Carette eye-tracking — {CILIA_ZIP}")
    print(f"participants in metadata: {len(meta)}  ({meta['Class'].value_counts().to_dict()});  TD ages "
          f"{td['Age'].min()}–{td['Age'].max()} y, TD sex {td['Gender'].value_counts().to_dict()}")

    cols = ["RecordingTime [ms]", "Trial", "Participant", "Category Right", "Index Right"]
    rows, durations, sample_steps = [], [], []
    seen, n_segments, n_duplicate = set(), 0, 0
    files = sorted((n for n in z.namelist() if n.endswith(".csv") and "Eye-tracking Output/" in n),
                   key=lambda n: int(Path(n).stem))
    for name in files:
        exp = int(Path(name).stem)
        df = pd.read_csv(z.open(name), usecols=cols, dtype={"Participant": str}, low_memory=False)
        df["pid"] = pd.to_numeric(df["Participant"], errors="coerce")
        df = df[df["pid"].isin(td.index)]
        for pid, part in df.groupby("pid"):
            minutes, events = 0.0, []
            for _, trial in part.groupby("Trial"):
                for seg in segments(trial.sort_values("RecordingTime [ms]")):
                    t = seg["RecordingTime [ms]"].to_numpy()
                    key = (int(pid), round(t[0]), round(t[-1]))
                    n_segments += 1
                    if key in seen:
                        n_duplicate += 1
                        continue
                    seen.add(key)
                    minutes += (t[-1] - t[0]) / 60000
                    sample_steps.append(np.median(np.diff(t)))
                    events += blink_events(seg)
            if minutes == 0:
                continue
            ev = np.array(events)
            plausible = ((ev >= SHORT_MS) & (ev <= LONG_MS)).sum() if len(ev) else 0
            rows.append(dict(exp=exp, pid=int(pid), age=td.loc[pid, "Age"], minutes=minutes, events=len(ev),
                             per_min=len(ev) / minutes, plausible_per_min=plausible / minutes))
            durations += [(exp, int(pid), d) for d in events]

    res = pd.DataFrame(rows)
    res["group"] = pd.cut(res["age"], [g[1] for g in AGE_GROUPS] + [AGE_GROUPS[-1][2]], right=False,
                          labels=[g[0] for g in AGE_GROUPS])
    print(f"segments (gap > {GAP_MS} ms splits): {n_segments}, skipped as duplicates of an earlier file: {n_duplicate}")
    print(f"TD child × experiment recordings: {len(res)}  (children {res['pid'].nunique()}, experiments "
          f"{res['exp'].nunique()}, total {res['minutes'].sum():.1f} min, per recording median "
          f"{res['minutes'].median():.2f} min, max {res['minutes'].max():.2f} min)")
    flagged = res[res["per_min"] > MAX_PLAUSIBLE_RATE]
    print(f"FLAG recordings > {MAX_PLAUSIBLE_RATE} events/min (tracking flicker, excluded from the group table): "
          + (", ".join(f"exp {r.exp} child {r.pid} ({r.per_min:.0f}/min)" for r in flagged.itertuples()) or "none"))
    all_res, res = res, res[res["per_min"] <= MAX_PLAUSIBLE_RATE]
    print(f"median sample step per trial: {np.median(sample_steps):.1f} ms "
          f"(5–95 %: {np.percentile(sample_steps, 5):.1f}–{np.percentile(sample_steps, 95):.1f} ms) "
          f"-> durations are quantised to about one sample")

    if per_child:
        print("\nper child per experiment (blink events/min; 'plausible' = events lasting 50–500 ms):")
        print(all_res.sort_values(["group", "pid", "exp"]).to_string(index=False, float_format=lambda v: f"{v:.2f}"))

    print("\nblink events per minute, one value per child × experiment:")
    print(f"  {'age':5s} {'children':>8s} {'recordings':>10s} {'minutes':>8s}   all events                 | 50–500 ms events only")
    for g, _, _ in AGE_GROUPS:
        sub = res[res["group"] == g]
        if sub.empty:
            print(f"  {g:5s} no recordings")
            continue
        a, b = sub["per_min"], sub["plausible_per_min"]
        print(f"  {g:5s} {sub['pid'].nunique():8d} {len(sub):10d} {sub['minutes'].sum():8.1f}   "
              f"mean {a.mean():5.1f} SD {a.std(ddof=1):5.1f} med {a.median():5.1f} | "
              f"mean {b.mean():5.1f} SD {b.std(ddof=1):5.1f} med {b.median():5.1f}")
    child = res.groupby(["group", "pid"], observed=True).apply(
        lambda s: s["events"].sum() / s["minutes"].sum(), include_groups=False).rename("per_min").reset_index()
    print("  per child (all experiments pooled, all events):")
    for g, _, _ in AGE_GROUPS:
        sub = child[child["group"] == g]["per_min"]
        if len(sub) > 1:
            print(f"    {g:5s} " + describe(sub))

    skip = set(zip(flagged["exp"], flagged["pid"]))
    d = np.array([x[2] for x in durations if (x[0], x[1]) not in skip])
    print(f"\nblink-event duration (right eye, TD, unique segments, flagged recordings excluded): n={len(d)} events")
    print("  percentiles ms: " + "  ".join(f"p{q}={np.percentile(d, q):.0f}" for q in (1, 5, 25, 50, 75, 95, 99))
          + f"  max={d.max():.0f}")
    edges = [0, 50, 100, 150, 200, 300, 400, 500, 1000, 2000, np.inf]
    hist, _ = np.histogram(d, bins=edges)
    for lo, hi, c in zip(edges[:-1], edges[1:], hist):
        print(f"  {lo:5.0f}–{hi:<5.0f} ms {c:6d}  {100 * c / len(d):5.1f} %  {'#' * int(round(60 * c / len(d)))}")
    short, long_ = (d < SHORT_MS).sum(), (d > LONG_MS).sum()
    print(f"  FLAG < {SHORT_MS} ms (likely 1-sample noise): {short} ({100 * short / len(d):.1f} %)")
    print(f"  FLAG > {LONG_MS} ms (likely look-away / tracking loss, not a blink): {long_} ({100 * long_ / len(d):.1f} %)")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--per-child", action="store_true", help="also print the Cilia per child × experiment table")
    args = parser.parse_args()
    mendeley(args.data)
    cilia(args.data, args.per_child)


if __name__ == "__main__":
    main()
