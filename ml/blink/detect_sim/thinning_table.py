"""Observed/true blink-rate ratio of a NAIVE counter, simulation under assumptions."""
import sys
import numpy as np
from looka_detect_sim import *
rng=np.random.default_rng(0)
print("mean P(>=1 frame inside blink)  [durations U(100,400) | U(60,200)]  and P(>=2 frames), gamma-renewal frames")
for dt,cf in ((33,.3),(100,.5),(270,.5)):
    t=pi_table(dt,cf)
    m1=np.trapezoid(t[DGRID>=100],DGRID[DGRID>=100])/300
    sel=(DGRID>=60)&(DGRID<=200); m2=np.trapezoid(t[sel],DGRID[sel])/140
    print(f"dt={dt} ms cvf={cf}: {m1:.2f} | {m2:.2f} | >=2 frames (U100-400): {pi_kmin2_mc(dt,cf,rng):.2f}")
print("naive observed/true (rows dt; cols p=.7,.85,.95), blink durations U(100,400); x0.905 if denominator = wall clock with 3.8 blackouts/min of 1.5 s")
for dt,cf in ((33,.3),(100,.5),(270,.5)):
    t=pi_table(dt,cf); m1=np.trapezoid(t[DGRID>=100],DGRID[DGRID>=100])/300
    print(dt,[round(p*m1,2) for p in (.7,.85,.95)], "wallclock:",[round(p*m1*.905,2) for p in (.7,.85,.95)])
