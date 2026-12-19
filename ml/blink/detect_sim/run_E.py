import sys, json
from looka_detect_sim import *
LAB = dict(cal_dt=33, cal_cvf=0.3, mon=[(33, 0.3, 1.0)], tau=0.25)
PHONE = dict(cal_dt=33, cal_cvf=0.3, mon=[(100, 0.5, 0.3), (270, 0.5, 0.7)], black=3.8, tau=0.25)
nm = "E deploy lab->phone, true blinks U(60,200), correction uses TRUE thinning"
r = run_scenario(Scn(name=nm, **dict(PHONE, correct=True, corr_true=True, dur=(60.0, 200.0))), N=3000, seed=11,
                 sc_tune=Scn(name="lab", **dict(LAB, correct=True, corr_true=True, dur=(60.0, 200.0))))
json.dump({nm: r}, open("results_E.json", "w"), indent=1)
