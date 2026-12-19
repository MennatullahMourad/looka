"""Scenario F (2026-11-21): the open task "re-run with the Cilia inter-blink dispersion (CV ~ 1.2)".

The main runs (run_all.py) assumed a within-child inter-blink CV of 0.4-1.0; Cilia's typically developing
children measured CV ~ 1.2 (Decision 2026-10-28), i.e. blinks are burstier, so a rate drop is harder to
see. Same model, detectors, false-alarm budget, N and seed as run_all.py; only these settings change:
  F1  = A2 (stable 100 ms frames, baseline drift tau 0.25) with CV 1.2
  F2  = A4 (phone load, tuned on phone, correction ON) with CV 1.2
  F3  = F2 with the Cilia population rate (cleaned A: 12.42 +- 6.83 blinks/min) instead of 20.5 +- 10.5
  F4  = an A36-like camera: steady ~15 fps (67 ms, CV_f 0.3) for calibration and monitoring, drift 0.25,
        CV 1.2, Cilia population (A36 spike: 14.5-14.9 fps)
Still a simulation under stated assumptions, NOT evidence about real children.
Run: python run_F.py [N]   ->  results_F.json ; table: python report.py results_F.json
"""
import json
import sys
import time

from looka_detect_sim import Scn, run_scenario

N = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
PHONE_MON = [(100, 0.5, 0.3), (270, 0.5, 0.7)]
PHONE = dict(cal_dt=33, cal_cvf=0.3, mon=PHONE_MON, black=3.8, tau=0.25)
CILIA = dict(mean=12.42, cv_b=6.83 / 12.42)
A36 = dict(cal_dt=67, cal_cvf=0.3, mon=[(67, 0.3, 1.0)], tau=0.25)

SC = {
    "F1 = A2 with within-child CV 1.2": dict(tau=0.25, cv_w=1.2),
    "F2 = A4 with within-child CV 1.2": dict(PHONE, correct=True, cv_w=1.2),
    "F3 = F2 + Cilia population 12.4 +- 6.8/min": dict(PHONE, correct=True, cv_w=1.2, **CILIA),
    "F4 A36-like 15 fps steady, CV 1.2, Cilia population": dict(A36, correct=True, cv_w=1.2, **CILIA),
}
results = {}
t0 = time.time()
for name, kw in SC.items():
    print(f"== {name}", flush=True)
    results[name] = run_scenario(Scn(name=name, **kw), N=N, seed=11)
    print(f"   {time.time() - t0:.0f} s", flush=True)
json.dump(results, open("results_F.json", "w"), indent=1)
