import json, sys
R=json.load(open(sys.argv[1] if len(sys.argv) > 1 else "results.json"))
short={"D1 fixed adult thr (tuned)":"D1 fixed","D2 per-child ratio window":"D2 ratio","D2p per-child Poisson window":"D2p pois","D3 EB-shrunk ratio window":"D3 EB-ratio","D4a CUSUM plug-in":"D4a CUSUM","D4b CUSUM EB-shrunk":"D4b CUSUM-EB","D5 Bayes SPRT (EB post.)":"D5 SPRT","ORACLE CUSUM (true rate)":"ORACLE"}
def f(x): return ">600" if x==float("inf") or x>1e8 else f"{x:.0f}"
def show(name, dets=None):
    r=R[name]; print(f"\n### {name}   diag: lt10={r['_diag']['share_base_lt10_true']:.3f} thr10 FA/h={r['_diag']['thr10_fa_mean_per_h']:.1f} (share>=1 FA: {r['_diag']['thr10_share_ge1']:.2f}) log-err plug={r['_diag']['rel_err_log_plugin_sd']:.2f} eb={r['_diag']['rel_err_log_eb_sd']:.2f}")
    print(f"{'det':14s} FA/h any>=1 >=3/h | s=.4: <2m <5m <10m med p90 | s=.6: <2m <5m <10m med p90")
    for k,v in r.items():
        if k=="_diag": continue
        if dets and short[k] not in dets: continue
        a,b=v["s0.4"],v["s0.6"]
        print(f"{short[k]:14s} {v['fa_mean']:4.2f} {v['fa_any']:4.2f} {v['fa_ge3']:4.2f} | {a['d2']:.2f} {a['d5']:.2f} {a['d10']:.2f} {f(a['med']):>4s} {f(a['p90']):>4s} | {b['d2']:.2f} {b['d5']:.2f} {b['d10']:.2f} {f(b['med']):>4s} {f(b['p90']):>4s}")
for n in R: show(n)
