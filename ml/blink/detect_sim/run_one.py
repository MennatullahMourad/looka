import sys, json
from looka_detect_sim import *
import time
t=time.time()
sc = Scn(name="S1_stable")
r = run_scenario(sc, N=1000, seed=3)
print(json.dumps(r["_diag"], indent=1))
print(time.time()-t)
