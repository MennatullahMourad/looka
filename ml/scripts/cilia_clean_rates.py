"""Cilia TD blink rates with the event-cleaning rule of Decision 2026-10-28 (fixed before any cleaned rate).

Loading, the 8.csv/11.csv de-duplication, the > 1 s segment split, right-eye Blink runs and the
untagged-gap definition come from cilia_blink_gate.py (imported, not copied).

Per segment of a typically developing (TD) child, every Blink run and every untagged gap is one of:
  A (primary)     run 50–500 ms -> blink (counted); run > 500 ms -> not visible (not counted, its time
                  removed from observation); run < 50 ms -> noise (dropped, time kept);
                  untagged tracking-loss gap -> removed from observation.
  B (sensitivity) every run counted; only untagged gaps removed.
  C (sensitivity) as A, but only 100–500 ms runs counted (50–100 ms dropped like noise).
Observation time = segment span (first to last sample) minus removed time. A run's removed time is
clipped to the segment end. Inter-blink intervals (onset to onset) are only taken inside a stretch
with no removed part; the sequence is split at every removed run/gap and at segment ends.
IBI CV = SD / mean of all of a child's IBIs, only for children with >= MIN_IBIS intervals.

Prints per-child tables to the screen only (nothing is written to disk).

Usage:  python ml/scripts/cilia_clean_rates.py [--data DIR]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from cilia_blink_gate import (DEFAULT_DATA, MIN_EVENTS, MIN_MINUTES, MIN_CHILDREN, SegmentDedup, blink_run_spans,
                              child_trials, load_meta, read_recording, recording_files, sample_steps,
                              segment_bounds, untagged_gaps)

DEFINITIONS = {  # name: (counted min ms, counted max ms, count every run)
    "A": (50, 500, False),
    "B": (0, np.inf, True),
    "C": (100, 500, False),
}
NOT_VISIBLE_MS = 500
AGE_STRATA = [("3-5", 3, 6), ("6-8", 6, 9), ("9-12", 9, 13)]  # [lo, hi) years
MIN_IBIS = 5


def segment_stats(t, b, med, lo, hi, count_all):
    """Observed ms, removed ms, number of blinks and IBIs (ms) of one segment under one definition."""
    d = np.diff(t)
    gaps = np.flatnonzero(untagged_gaps(d, b, med))
    items = [(k + 0.5, "gap", k) for k in gaps] + [(i, "run", (i, onset, end))
                                                   for i, _, onset, end in blink_run_spans(t, b)]
    removed, blinks, ibis, onsets = 0.0, 0, [], []

    def close():
        ibis.extend(np.diff(onsets))
        onsets.clear()

    for _, kind, x in sorted(items):
        if kind == "gap":
            removed += d[x]
            close()
            continue
        _, onset, end = x
        dur = end - onset
        if count_all or lo <= dur <= hi:
            blinks += 1
            onsets.append(onset)
        elif dur > NOT_VISIBLE_MS:
            removed += min(end, t[-1]) - onset
            close()
        # else: noise (or 50–100 ms under C) -> dropped, time kept, sequence continues
    close()
    span = t[-1] - t[0]
    return span, removed, blinks, ibis


def summary(x):
    x = np.asarray(x, dtype=float)
    if len(x) == 0:
        return "n=0"
    q1, q3 = np.percentile(x, [25, 75])
    sd = x.std(ddof=1) if len(x) > 1 else float("nan")
    return (f"n={len(x):2d}  mean {x.mean():6.2f}  SD {sd:6.2f}  median {np.median(x):6.2f}  "
            f"IQR {q1:6.2f}–{q3:6.2f}  min {x.min():6.2f}  max {x.max():6.2f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    args = parser.parse_args()

    meta = load_meta(args.data)
    td_meta = meta[meta["Class"] == "TD"]
    acc = {k: {} for k in DEFINITIONS}  # definition -> child -> [span, removed, blinks, ibis, recordings]
    dedup = SegmentDedup()
    run_states = {"blink 50–500": 0, "not visible >500": 0, "noise <50": 0}

    for path in recording_files(args.data):
        df = read_recording(path)
        med = sample_steps(df).median()
        for pid, t, b in child_trials(df, meta):
            if pid not in td_meta.index:
                continue
            for a, z in segment_bounds(t):
                ts, bs = t[a:z], b[a:z]
                if not dedup.is_new(pid, ts):
                    continue
                for _, _, onset, end in blink_run_spans(ts, bs):
                    dur = end - onset
                    run_states["noise <50" if dur < 50 else "not visible >500" if dur > NOT_VISIBLE_MS
                               else "blink 50–500"] += 1
                for name, (lo, hi, count_all) in DEFINITIONS.items():
                    span, removed, blinks, ibis = segment_stats(ts, bs, med, lo, hi, count_all)
                    c = acc[name].setdefault(pid, [0.0, 0.0, 0, [], set()])
                    c[0] += span
                    c[1] += removed
                    c[2] += blinks
                    c[3] += ibis
                    c[4].add(int(path.stem))

    print(f"TD children in metadata: {len(td_meta)}; segments seen {dedup.segments:,}, "
          f"duplicates skipped {dedup.duplicates:,}")
    print(f"Blink runs of TD children by state (definition A): {run_states}\n")

    tables = {}
    for name, (lo, hi, count_all) in DEFINITIONS.items():
        rows = []
        for pid, (span, removed, blinks, ibis, recs) in acc[name].items():
            obs_min = (span - removed) / 60000
            ibis = np.asarray(ibis, dtype=float)
            cv = ibis.std(ddof=1) / ibis.mean() if len(ibis) >= MIN_IBIS else np.nan
            rows.append(dict(pid=pid, age=td_meta.loc[pid, "Age"], recordings=len(recs), span_min=span / 60000,
                             obs_min=obs_min,
                             removed_pct=100 * removed / span if span else np.nan, blinks=blinks,
                             rate=blinks / obs_min if obs_min > 0 else np.nan, n_ibi=len(ibis), ibi_cv=cv))
        tab = pd.DataFrame(rows).set_index("pid").sort_values("age")
        tab["stratum"] = pd.cut(tab["age"], [s[1] for s in AGE_STRATA] + [AGE_STRATA[-1][2]], right=False,
                                labels=[s[0] for s in AGE_STRATA])
        tab["usable"] = (tab["obs_min"] >= MIN_MINUTES) & (tab["blinks"] >= MIN_EVENTS)
        tables[name] = tab

        rule = "all runs counted" if count_all else f"blinks = {lo:.0f}–{hi:.0f} ms, > {NOT_VISIBLE_MS} ms removed"
        print("=" * 100)
        print(f"Definition {name} ({rule}; untagged gaps removed) — per child, screen only")
        print(f"{'id':>4s} {'age':>5s} {'strat':>5s} {'recs':>4s} {'obs min':>7s} {'removed':>7s} {'blinks':>6s} "
              f"{'bl/min':>6s} {'IBIs':>5s} {'IBI CV':>6s} {'usable':>6s}")
        for pid, r in tab.iterrows():
            print(f"{pid:4d} {r.age:5.1f} {r.stratum:>5s} {r.recordings:4d} {r.obs_min:7.2f} {r.removed_pct:6.1f}% "
                  f"{r.blinks:6d} {r.rate:6.1f} {r.n_ibi:5d} {r.ibi_cv:6.2f} {'yes' if r.usable else 'no':>6s}")
        print()

    print("=" * 100)
    print(f"AGGREGATES — TD children; usable = >= {MIN_MINUTES} min observed and >= {MIN_EVENTS} blinks")
    for name, tab in tables.items():
        u = tab[tab["usable"]]
        removed_all = 100 * (1 - tab["obs_min"].sum() / tab["span_min"].sum())
        print(f"\n[{name}] usable {len(u)} / {len(tab)}  (observed {tab['obs_min'].sum():.1f} min in total, "
              f"{removed_all:.1f} % of recorded time removed; per child removed median {tab['removed_pct'].median():.1f} %)")
        print(f"    blinks/min, usable:  {summary(u['rate'])}")
        print(f"    IBI CV, usable with >= {MIN_IBIS} IBIs: n={u['ibi_cv'].notna().sum()}, median over children "
              f"{u['ibi_cv'].median():.2f} (IQR {u['ibi_cv'].quantile(.25):.2f}–{u['ibi_cv'].quantile(.75):.2f})")
        for s, _, _ in AGE_STRATA:
            us, all_s = u[u["stratum"] == s], tab[tab["stratum"] == s]
            print(f"    {s:5s} usable {len(us):2d} / {len(all_s):2d}:  {summary(us['rate'])}")
        if name == "A" and len(u) < MIN_CHILDREN:
            print(f"    !!! Definition A: only {len(u)} usable TD children (< {MIN_CHILDREN}). Filter NOT relaxed.")

    print("\nDoes the child ranking depend on the rule? Spearman rank correlation of per-child blinks/min")
    a = tables["A"]
    for other in ("B", "C"):
        o = tables[other]
        both = a.index[a["usable"] & o.reindex(a.index)["usable"].fillna(False).astype(bool)]
        rho, p = stats.spearmanr(a.loc[both, "rate"], o.loc[both, "rate"])
        rho_all, p_all = stats.spearmanr(a["rate"], o.reindex(a.index)["rate"], nan_policy="omit")
        print(f"  A vs {other}: usable in both n={len(both)} rho={rho:.3f} (p={p:.2g});  "
              f"all TD n={len(a)} rho={rho_all:.3f} (p={p_all:.2g})")


if __name__ == "__main__":
    main()
