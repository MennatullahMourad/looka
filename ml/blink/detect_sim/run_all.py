"""Driver: runs all scenarios, writes results.json. Main script = looka_detect_sim.py"""
import sys, json, time
from looka_detect_sim import *

N = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
PHONE_MON = [(100, 0.5, 0.3), (270, 0.5, 0.7)]
LAB = dict(cal_dt=33, cal_cvf=0.3, mon=[(33, 0.3, 1.0)], tau=0.25)
PHONE = dict(cal_dt=33, cal_cvf=0.3, mon=PHONE_MON, black=3.8, tau=0.25)

SC = {}
# --- main scenarios
SC["A1 stable (dt100->100, tau0)"]        = dict()
SC["A2 stable + drift tau.25"]            = dict(tau=0.25)
SC["A3 lab dt33, tau.25"]                 = dict(LAB)
SC["A4 phone-load, tuned on phone, corr ON"]  = dict(PHONE, correct=True)
SC["A5 phone-load, tuned on phone, corr OFF"] = dict(PHONE, correct=False)
# --- sensitivity around A1
SC["B1 cvw0.4"]   = dict(cv_w=0.4)
SC["B2 cvw1.0 (Poisson)"] = dict(cv_w=1.0)
SC["B3 cv_between 0.3"] = dict(cv_b=0.3)
SC["B4 gamma population"] = dict(dist="gamma")
SC["B5 p=0.7"] = dict(p=0.7, p_nom=0.7)
SC["B6 cal 15s"] = dict(cal_s=15)
SC["B7 cal 30s"] = dict(cal_s=30)
SC["B8 cal 120s"] = dict(cal_s=120)
SC["B9 cal 300s"] = dict(cal_s=300)
SC["B10 instant onset (ramp 0)"] = dict(ramp=0)
SC["B11 const 270ms, p=.7"] = dict(cal_dt=270, mon=[(270, 0.5, 1.0)], p=0.7, p_nom=0.7)
SC["B12 cal 30s, literature prior, p_nom correct"] = dict(cal_s=30, prior="lit")
SC["B13 cal 30s, literature prior, true p=.7 vs nominal .95"] = dict(cal_s=30, prior="lit", p=0.7, p_nom=0.95)
SC["B14 cal 30s, literature prior, true pop mean 14.4 (prior says 20.5)"] = dict(cal_s=30, prior="lit", mean=20.5*0.7, lit_mean_mult=1/0.7)
SC["B15 calibration contaminated (already 0.7x)"] = dict(cal_supp=0.7)
SC["B16 within-CV 0.4-1.0 per child"] = dict(cv_w=(0.4, 1.0))
SC["B17 const 270ms, needs>=2 frames (p_eff .21)"] = dict(cal_dt=270, mon=[(270, 0.5, 1.0)], p=0.21, p_nom=0.21)

only = sys.argv[2:] if len(sys.argv) > 2 else None
results = {}
t0 = time.time()
for name, kw in SC.items():
    if only and not any(name.startswith(o) for o in only): continue
    print(f"== {name}", flush=True)
    results[name] = run_scenario(Scn(name=name, **kw), N=N, seed=11)

# --- deployment shift: tune in lab (33 ms), deploy on phone-load
for corr in (True, False):
    nm = f"C deploy lab->phone, corr {'ON' if corr else 'OFF'}"
    if only and not any(nm.startswith(o) for o in only): continue
    print(f"== {nm}", flush=True)
    results[nm] = run_scenario(Scn(name=nm, **dict(PHONE, correct=corr)), N=N, seed=11,
                               sc_tune=Scn(name="lab", **dict(LAB, correct=corr)))
# deployment shift with WRONG blink-duration prior: true children's blinks U(60,200) ms, correction assumes U(100,400)
nm = "D deploy lab->phone, corr ON, true blinks U(60,200) (assumed U(100,400))"
if not only or nm.startswith(tuple(only)):
    print("==", nm, flush=True)
    results[nm] = run_scenario(Scn(name=nm, **dict(PHONE, correct=True, dur=(60.0, 200.0))), N=N, seed=11,
                               sc_tune=Scn(name="lab", **dict(LAB, correct=True, dur=(60.0, 200.0))))
# B14 variant: prior mean wrong by x0.7 of true population
if not only or any("B14" in o for o in only):
    pass
json.dump(results, open("results.json" if not only else "results_partial.json", "w"), indent=1)
print("done", time.time() - t0)
