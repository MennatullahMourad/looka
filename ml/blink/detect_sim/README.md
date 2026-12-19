# detect_sim — how long must a phone watch a child to see a blink-rate drop?

**Simulation under stated, unverified assumptions. It is NOT evidence about real children.**

Question: with a phone front camera (missed blinks at low or irregular frame rate, camera
blackouts, a baseline that drifts between calibration and monitoring), how many seconds are
needed to detect a drop in a child's blink rate *against the child's own baseline* at a fixed
false-alarm budget (1 alarm / hour on healthy children)? Detectors compared: fixed adult
threshold, per-child ratio window, Poisson window, empirical-Bayes ratio, CUSUM (plug-in and
empirical-Bayes), Bayes SPRT, and an oracle CUSUM that knows the true rate.

The numbers quoted in `PROJECT.md` (Decision 2026-10-24) come from here.

## Files
| File | What |
|---|---|
| `looka_detect_sim.py` | Generative model, detectors, `run_scenario` (numpy + scipy) |
| `run_all.py` | All scenarios (A1–A5, B1–B17, C, D) → `results.json` (default N = 3000 children, seed 11) |
| `run_E.py` | Scenario E → `results_E.json` |
| `run_one.py` | Quick smoke run (N = 1000) |
| `report.py` | Prints the table from `results.json` (`report.txt` is its saved output) |
| `thinning_table.py`, `analysis_misc.py` | Side calculations: observed/true ratio of a naive blink counter; how often suppression looks like a healthy low blinker |
| `run_F.py` | Scenario F (2026-11-21): CV 1.2 (Cilia), Cilia population rate, an A36-like 15 fps camera → `results_F.json`, table `report_F.txt` |
| `results.json`, `results_E.json`, `results_F.json`, `report.txt`, `report_F.txt` | Saved aggregate results (no data) |

## Run
```
pip install numpy scipy
python ml/blink/detect_sim/run_all.py      # writes results.json in the current folder
python ml/blink/detect_sim/report.py       # reads results.json in the current folder
python ml/blink/detect_sim/run_F.py        # scenario F -> results_F.json (about 1 minute)
python ml/blink/detect_sim/report.py results_F.json
```

## Reproducibility check (2026-10-28)
`run_all.py` (N = 3000, seed 11, about 7 minutes) was re-run from this folder: all 25 scenarios
gave exactly the same numbers as the saved `results.json`, and `report.py` reproduces `report.txt`.
Not re-run after the move: `run_E.py` (`results_E.json`), `run_one.py`, `thinning_table.py`,
`analysis_misc.py`.

## Assumptions to keep in mind
- Blink rate per child: lognormal, mean 20.5/min, SD 10.5 (the 45-children numbers quoted in
  Decision 2026-10-23; `ml/scripts/children_blink_stats.py` later gave 20.6 ± 9.5 for n = 42).
- Within-child spread of inter-blink intervals: CV 0.4–1.0. **Cilia children measured CV ≈ 1.2**
  (Decision 2026-10-28), so the detection delays here are probably optimistic. Re-run with CV 1.2 on
  2026-11-21: `run_F.py` (see `report_F.txt`): detection is clearly slower.
- Blink duration U(100, 400) ms (scenario D/E test U(60, 200)); suppression to 0.4× or 0.6× of the
  child's own baseline; one seed.
- Detector parameters are tuned on simulated children and evaluated on fresh ones; nothing here
  was fitted to real phone recordings.

## Scenario F result (2026-11-21, N = 3000, seed 11)
In F3 and F4 the tuned D1 / D2 / D3 did not meet the false-alarm budget (2.8 and 1.6 alarms / hour instead of ~1): read only D2p, D4a, D4b, D5 and the oracle there. With CV 1.2 and the Cilia population on an A36-like camera (F4), a drop to 0.4x the child's baseline is found within 5 min in 53 % (D5 SPRT, median 260 s) and within 10 min in 64-69 % (D5 / D4b); a drop to 0.6x within 10 min in at most 41 %. Under the old CV 0.7 (A2) the same numbers were 83 % / 90 % (D5, median 115 s).
