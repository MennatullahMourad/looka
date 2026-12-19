#!/usr/bin/env python3
"""
LOOKA red-team: how long must a phone watch a child to detect blink suppression?

*** SIMULATION UNDER STATED, UNVERIFIED ASSUMPTIONS. NOT EVIDENCE ABOUT REAL CHILDREN. ***

Generative model (all numbers are assumptions taken from the brief):
  * baseline blink rate per child: lognormal or gamma, mean 20.5/min, SD 10.5 (CV 0.51)
  * blinks: gamma renewal process, within-child CV of inter-blink interval 0.4-1.0
  * suppression: rate multiplied by s (0.4 / 0.6) of the child's OWN baseline, optional 60 s linear onset
  * blink duration U(100,400) ms; frames form a gamma renewal process (mean dt, CV_f);
    blink seen only if >=1 frame lands inside it, then recalled with prob p
  * blackouts (camera taken away): Poisson, 1-2 s each, blink lost, exposure known to detector
  * optional session drift tau: log-SD of baseline change between calibration and monitoring
Detectors are tuned to a false-alarm budget of 1 alarm / hour averaged over healthy children
(alarm -> reset, 120 s mute), then evaluated on fresh populations.
"""
import sys, time, json
import numpy as np
from scipy import stats, optimize, special

BIN = 5.0                 # seconds per bin
DMIN, DMAX, G = 40.0, 400.0, 73       # grid for blink duration (ms), 5 ms steps
DGRID = np.linspace(DMIN, DMAX, G)


# ----------------------------------------------------------------- population
def sample_baselines(n, rng, mean=20.5, cv=10.5 / 20.5, dist="lognormal"):
    if dist == "lognormal":
        s2 = np.log1p(cv ** 2)
        return rng.lognormal(np.log(mean) - s2 / 2, np.sqrt(s2), n)
    k = 1 / cv ** 2
    return rng.gamma(k, mean / k, n)


# ----------------------------------------------------------------- frame process
def pi_table(dt, cvf):
    """P(at least one camera frame falls inside a blink of length d), stationary gamma-renewal frames."""
    x = np.linspace(0, DMAX, 4001)
    k = 1 / cvf ** 2
    S = stats.gamma.sf(x, k, scale=dt / k)
    cum = np.concatenate([[0], np.cumsum((S[1:] + S[:-1]) / 2 * np.diff(x))])
    return np.minimum(np.interp(DGRID, x, cum) / dt, 1.0)


def pi_kmin2_mc(dt, cvf, rng, n=200000):
    """MC: P(>=2 frames inside blink), d ~ U(100,400)."""
    k = 1 / cvf ** 2
    d = rng.uniform(100.0, 400.0, n)
    # stationary start approximated by burn-in of 20 intervals
    g = rng.gamma(k, dt / k, (n, 20 + int(500 / dt * 2) + 12))
    t = np.cumsum(g, axis=1) - 20 * dt
    start = rng.uniform(0, 1, n) * 0  # blink starts at 0 after burn-in
    c = ((t >= 0) & (t < d[:, None])).sum(axis=1)
    return (c >= 2).mean()


# ----------------------------------------------------------------- one session
def sim_session(lam, cv, T, sched, TAB, pdet, black_rate, ramp, s, tau, rng, dur=(100.0, 400.0)):
    """returns detected-blink counts per 5 s bin and exposure (seconds) per bin."""
    nb = len(sched)
    lam_eff = lam * (np.exp(tau * rng.standard_normal() - tau ** 2 / 2) if tau > 0 else 1.0)
    mg = 60.0 / lam_eff
    if s == 1.0:
        uT = T
    elif ramp > 0:
        uR = ramp * (1 + s) / 2
        uT = uR + s * (T - ramp) if T > ramp else T + (s - 1) * T ** 2 / (2 * ramp)
    else:
        uT = s * T
    burn = 8 * mg
    k = 1 / cv ** 2
    ncap = int((uT + burn) / mg * 1.3 + 30)
    u = np.cumsum(rng.gamma(k, mg / k, ncap))
    while u[-1] < uT + burn:
        u = np.concatenate([u, u[-1] + np.cumsum(rng.gamma(k, mg / k, ncap))])
    u = u - burn
    u = u[(u >= 0) & (u < uT)]
    if s == 1.0:
        t = u
    elif ramp > 0:
        uR = ramp * (1 + s) / 2
        a = (s - 1) / (2 * ramp)
        t = np.where(u <= uR, (-1 + np.sqrt(np.maximum(1 + 4 * a * u, 0))) / (2 * a), ramp + (u - uR) / s)
    else:
        t = u / s
    m = len(t)
    d = rng.uniform(dur[0], dur[1], m)
    bi = np.minimum((t / BIN).astype(int), nb - 1)
    gi = (d - DMIN) / (DMAX - DMIN) * (G - 1)
    i0 = np.minimum(gi.astype(int), G - 2)
    w = gi - i0
    r = sched[bi]
    pv = TAB[r, i0] * (1 - w) + TAB[r, i0 + 1] * w
    det = rng.random(m) < pdet * pv
    # blackouts
    expo = np.full(nb, BIN)
    if black_rate > 0:
        K = rng.poisson(black_rate * T / 60)
        if K > 0:
            st = np.sort(rng.uniform(0, T - 2, K))
            du = rng.uniform(1, 2, K)
            if K > 1:
                du[:-1] = np.minimum(du[:-1], np.diff(st))
            idx = np.searchsorted(st, t, side="right")
            inb = (idx > 0) & (t < st[np.maximum(idx - 1, 0)] + du[np.maximum(idx - 1, 0)])
            det &= ~inb
            cd = np.concatenate([[0], np.cumsum(du)])
            edges = np.arange(nb + 1) * BIN
            ie = np.searchsorted(st, edges, side="right")
            B = np.where(ie > 0, cd[np.maximum(ie - 1, 0)] +
                         np.clip(edges - st[np.maximum(ie - 1, 0)], 0, du[np.maximum(ie - 1, 0)]), 0.0)
            expo = BIN - np.diff(B)
    counts = np.bincount(bi[det], minlength=nb).astype(np.float32)
    return counts, expo.astype(np.float32)


def make_sched(nb, rng, probs, seg=(6, 24)):
    """per-bin regime index (1..R-1) from piecewise-constant segments."""
    out = np.empty(nb, dtype=np.int16)
    pos = 0
    ids = np.arange(1, len(probs) + 1)
    while pos < nb:
        L = rng.integers(seg[0], seg[1] + 1)
        out[pos:pos + L] = rng.choice(ids, p=probs)
        pos += L
    return out


# ----------------------------------------------------------------- scenario / population
BASE = dict(
    name="base", mean=20.5, cv_b=10.5 / 20.5, dist="lognormal",
    cv_w=0.7,                       # within-child inter-blink CV
    cal_s=60, cal_dt=100, cal_cvf=0.5,
    mon=[(100, 0.5, 1.0)],          # (dt ms, cv_f, prob) segments in monitoring
    p=0.85, p_nom=0.85, black=0.0, tau=0.0, ramp=60, correct=True,
    prior="fit",                    # fit | lit
    dur=(100.0, 400.0),             # TRUE blink duration range (ms); correction ALWAYS assumes U(100,400)
    cal_supp=1.0,                   # calibration taken while already suppressed by this factor
)


class Scn:
    def __init__(self, **kw):
        c = dict(BASE); c.update(kw); self.c = c
        regs = [(c["cal_dt"], c["cal_cvf"])] + [(m[0], m[1]) for m in c["mon"]]
        self.TAB = np.array([pi_table(dt, cf) for dt, cf in regs])
        msk = DGRID >= 100.0
        self.pibar = np.trapezoid(self.TAB[:, msk], DGRID[msk], axis=1) / 300.0   # ASSUMED duration prior U(100,400)
        lo, hi = c["dur"]; mt = (DGRID >= lo) & (DGRID <= hi)
        self.pibar_true = np.trapezoid(self.TAB[:, mt], DGRID[mt], axis=1) / (DGRID[mt][-1] - DGRID[mt][0])
        self.mprobs = np.array([m[2] for m in c["mon"]], dtype=float)
        self.mprobs /= self.mprobs.sum()


def make_pop(n, rng, sc, T, s, ramp=None):
    c = sc.c
    ramp = c["ramp"] if ramp is None else ramp
    lam = sample_baselines(n, rng, c["mean"], c["cv_b"], c["dist"])
    cvw = rng.uniform(c["cv_w"][0], c["cv_w"][1], n) if isinstance(c["cv_w"], (tuple, list)) else np.full(n, c["cv_w"])
    nbc = int(np.ceil(c["cal_s"] / BIN)); nb = int(T / BIN)
    ncal = np.zeros(n); ecal = np.zeros(n)
    cnt = np.zeros((n, nb), np.float32); exp_ = np.zeros((n, nb), np.float32)
    sched = np.zeros((n, nb), np.int16)
    sc_cal = np.zeros(nbc, np.int16)
    for i in range(n):
        a, b = sim_session(lam[i] * c["cal_supp"], cvw[i], nbc * BIN, sc_cal, sc.TAB, c["p"], c["black"], 0, 1.0, 0.0, rng, c["dur"])
        ncal[i] = a.sum(); ecal[i] = b.sum()
        sched[i] = make_sched(nb, rng, sc.mprobs)
        cnt[i], exp_[i] = sim_session(lam[i], cvw[i], nb * BIN, sched[i], sc.TAB, c["p"], c["black"],
                                      ramp, s, c["tau"], rng, c["dur"])
    return dict(lam=lam, ncal=ncal, ecal=ecal, cnt=cnt, expo=exp_, sched=sched)


# ----------------------------------------------------------------- empirical Bayes prior
def fit_gamma_prior(n, e_min):
    def nll(th):
        a, b = np.exp(th)
        return -np.sum(special.gammaln(n + a) - special.gammaln(a) - special.gammaln(n + 1)
                       + a * np.log(b / (b + e_min)) + n * np.log(e_min / (b + e_min)))
    r = optimize.minimize(nll, np.log([3.0, 0.15]), method="Nelder-Mead")
    return np.exp(r.x)


def baselines(sc, pop, train):
    """returns dict of reference rates (observed units at calibration regime, per minute)."""
    c = sc.c
    e_min = pop["ecal"] / 60
    out = {}
    out["plugin"] = np.maximum(pop["ncal"], 0.5) / e_min
    if c["prior"] == "fit":
        al, be = fit_gamma_prior(train["ncal"], train["ecal"] / 60)
    else:  # published prior (true units) mapped to observed units by the NOMINAL thinning
        al = 1 / c["cv_b"] ** 2
        mean_obs = c["mean"] * c.get("lit_mean_mult", 1.0) * c["p_nom"] * sc.pibar[0]
        be = al / mean_obs
    out["prior"] = (al, be)
    a_i = al + pop["ncal"]; b_i = be + e_min
    out["eb"] = a_i / b_i
    out["post"] = (a_i, b_i)
    out["oracle"] = pop["lam"] * c["p"] * sc.pibar_true[0]
    return out


# ----------------------------------------------------------------- detectors
def roll_sum(M, W):
    cs = np.cumsum(M, axis=1, dtype=np.float64)
    out = cs.copy(); out[:, W:] -= cs[:, :-W]
    return out


def count_alarms(cand, mute):
    """cand bool (N,nb). Alarm -> mute for `mute` bins. returns (n_alarms, first_bin or nb)."""
    N, nb = cand.shape
    m = np.zeros(N, int); na = np.zeros(N, int); first = np.full(N, nb)
    for b in range(nb):
        act = m == 0
        al = cand[:, b] & act
        na += al
        first = np.where(al & (first == nb), b, first)
        m = np.where(al, mute, np.maximum(m - 1, 0))
    return na, first


def window_stat(pop, E, ref, kind, W=12):
    """statistic matrix for window rules; alarm if stat < thr. NaN where not valid."""
    n = pop["cnt"]; e = pop["expo"]
    nW = roll_sum(n, W); EW = roll_sum(E, W); eW = roll_sum(e, W)
    valid = (np.arange(n.shape[1]) >= W - 1)[None, :] & (eW >= 30)
    if kind == "ratio":           # observed rate / expected rate
        st = nW / np.maximum(ref[:, None] * EW, 1e-9)
    elif kind == "pois":          # lower-tail Poisson p-value at the child's own reference
        st = stats.poisson.cdf(nW, np.maximum(ref[:, None] * EW, 1e-9))
    elif kind == "rate":          # fixed adult threshold: rate per minute
        st = nW / np.maximum(EW, 1e-9)
    st = np.where(valid, st, np.inf)
    return st


def run_cusum(pop, E, ref, s0, h, mute=24):
    n = pop["cnt"]; N, nb = n.shape
    S = np.zeros(N); m = np.zeros(N, int); na = np.zeros(N, int); first = np.full(N, nb)
    ls = np.log(s0)
    for b in range(nb):
        act = m == 0
        inc = n[:, b] * ls + (1 - s0) * ref * E[:, b]
        S = np.where(act, np.maximum(0, S + inc), 0.0)
        al = act & (S > h)
        na += al
        first = np.where(al & (first == nb), b, first)
        S[al] = 0
        m = np.where(al, mute, np.maximum(m - 1, 0))
    return na, first


def run_sprt(pop, E, post, s0, A, B=3.0, mute=24):
    a, b0 = post
    n = pop["cnt"]; N, nb = n.shape
    nc = np.zeros(N); Ec = np.zeros(N); m = np.zeros(N, int); na = np.zeros(N, int); first = np.full(N, nb)
    ls = np.log(s0)
    for b in range(nb):
        act = m == 0
        nc = np.where(act, nc + n[:, b], 0.0); Ec = np.where(act, Ec + E[:, b], 0.0)
        r = (b0 + Ec) / (b0 + s0 * Ec)
        lbf = a * np.log(r) + nc * (ls + np.log(r))
        al = act & (lbf > A)
        rs = act & (lbf < -B)
        na += al
        first = np.where(al & (first == nb), b, first)
        nc = np.where(al | rs, 0.0, nc); Ec = np.where(al | rs, 0.0, Ec)
        m = np.where(al, mute, np.maximum(m - 1, 0))
    return na, first


def geo_bisect(f, lo, hi, increasing, target=1.0, it=13):
    """f(param)=mean false alarms/hour. returns largest-FA param that still satisfies f<=target."""
    for _ in range(it):
        mid = np.sqrt(lo * hi)
        v = f(mid)
        too_many = v > target
        if too_many == increasing:
            hi = mid
        else:
            lo = mid
    return lo if increasing else hi


# ----------------------------------------------------------------- experiment driver
S0 = 0.5   # reference suppression factor of CUSUM / SPRT (between the 0.4 and 0.6 truths)


def run_scenario(sc, N=2000, seed=1, T_h0=3600, T_h1=600, svals=(0.4, 0.6), dets=None, verbose=True, sc_tune=None):
    rng = np.random.default_rng(seed)
    c = sc.c
    sct = sc_tune or sc
    t0 = time.time()
    h0t = make_pop(N, rng, sct, T_h0, 1.0)
    h0e = make_pop(N, rng, sc, T_h0, 1.0)
    h1 = {s: make_pop(N, rng, sc, T_h1, s) for s in svals}
    if verbose: print(f"  sims done {time.time()-t0:.0f}s", flush=True)

    def Es(pop, sc=sc):
        c = sc.c
        pb = sc.pibar_true if c.get("corr_true") else sc.pibar   # corr_true: correction uses the TRUE thinning (idealised emulated-fps calibration)
        corr = pb[pop["sched"]] / pb[0] if c["correct"] else np.ones_like(pop["cnt"])
        E_cal = pop["expo"] / 60 * corr            # corrected expected-exposure (minutes, cal-regime-equivalent)
        piT = (c["p_nom"] * pb[pop["sched"]]) if c["correct"] else np.ones_like(pop["cnt"])
        E_true = pop["expo"] / 60 * piT            # adult-threshold units (true blinks/min)
        return E_cal, E_true

    bl_t = baselines(sct, h0t, h0t)
    bl_e = baselines(sc, h0e, h0t)
    bl_1 = {s: baselines(sc, h1[s], h0t) for s in svals}
    Eh0t, Eh0e = Es(h0t, sct), Es(h0e)
    Eh1 = {s: Es(h1[s]) for s in svals}
    mute = 24
    hrs = T_h0 / 3600

    # detector definitions: name -> (builder of eval function(pop,E,bl,param)->(na,first), range, increasing)
    D = {}
    D["D1 fixed adult thr (tuned)"] = ("win", "rate", None, 0.02, 40, True)
    D["D2 per-child ratio window"] = ("win", "ratio", "plugin", 0.02, 1.0, True)
    D["D2p per-child Poisson window"] = ("win", "pois", "plugin", 1e-9, 0.5, True)
    D["D3 EB-shrunk ratio window"] = ("win", "ratio", "eb", 0.02, 1.0, True)
    D["D4a CUSUM plug-in"] = ("cus", None, "plugin", 0.3, 60, False)
    D["D4b CUSUM EB-shrunk"] = ("cus", None, "eb", 0.3, 60, False)
    D["D5 Bayes SPRT (EB post.)"] = ("spr", None, "post", 0.3, 60, False)
    D["ORACLE CUSUM (true rate)"] = ("cus", None, "oracle", 0.3, 60, False)
    if dets: D = {k: v for k, v in D.items() if any(k.startswith(x) for x in dets)}

    def evaluate(kind, sub, rkey, pop, Etuple, bl, param):
        E_cal, E_true = Etuple
        if kind == "win":
            if sub == "rate":
                st = window_stat(pop, E_true, np.ones(len(pop["lam"])), "rate")
            else:
                st = window_stat(pop, E_cal, bl[rkey], sub)
            return count_alarms(st < param, mute)
        if kind == "cus":
            return run_cusum(pop, E_cal, bl[rkey], S0, param, mute)
        return run_sprt(pop, E_cal, bl["post"], S0, param, 3.0, mute)

    res = {}
    # cache window stats for tuning (independent of threshold)
    for name, (kind, sub, rkey, lo, hi, inc) in D.items():
        if kind == "win":
            if sub == "rate":
                st_t = window_stat(h0t, Eh0t[1], np.ones(N), "rate")
            else:
                st_t = window_stat(h0t, Eh0t[0], bl_t[rkey], sub)
            f = lambda th: count_alarms(st_t < th, mute)[0].mean() / hrs
        elif kind == "cus":
            f = lambda th: run_cusum(h0t, Eh0t[0], bl_t[rkey], S0, th, mute)[0].mean() / hrs
        else:
            f = lambda th: run_sprt(h0t, Eh0t[0], bl_t["post"], S0, th, 3.0, mute)[0].mean() / hrs
        par = geo_bisect(f, lo, hi, inc)
        na, _ = evaluate(kind, sub, rkey, h0e, Eh0e, bl_e, par)
        fa = na / hrs
        row = dict(param=float(par), fa_mean=float(fa.mean()), fa_any=float((fa >= 1).mean()),
                   fa_ge3=float((fa >= 3).mean()), fa_p90=float(np.percentile(fa, 90)))
        for s in svals:
            _, first = evaluate(kind, sub, rkey, h1[s], Eh1[s], bl_1[s], par)
            tt = np.where(first < h1[s]["cnt"].shape[1], (first + 1) * BIN, np.inf)
            lam1 = h1[s]["lam"]
            strata = {}
            for nm, lo_, hi_ in (("<10", 0, 10), ("10-20", 10, 20), ("20-30", 20, 30), (">30", 30, 1e9)):
                mk = (lam1 >= lo_) & (lam1 < hi_)
                strata[nm] = dict(n=int(mk.sum()), d2=float((tt[mk] <= 120).mean()), d5=float((tt[mk] <= 300).mean()),
                                  d10=float((tt[mk] <= 600).mean()))
            row[f"strata{s}"] = strata
            row[f"s{s}"] = dict(d2=float((tt <= 120).mean()), d5=float((tt <= 300).mean()),
                                d10=float((tt <= 600).mean()),
                                med=float(np.sort(tt)[len(tt)//2]), p90=float(np.sort(tt)[int(0.9*len(tt))]))
        res[name] = row
        if verbose:
            print(f"  {name:32s} par={par:8.4g} FA={row['fa_mean']:.2f}/h any={row['fa_any']:.2f} "
                  f"| s.4 d2={row['s0.4']['d2']:.2f} med={row['s0.4']['med']:.0f} | "
                  f"s.6 d2={row['s0.6']['d2']:.2f} d10={row['s0.6']['d10']:.2f} med={row['s0.6']['med']:.0f}"
                  f"  [{time.time()-t0:.0f}s]", flush=True)
    # extra diagnostics
    diag = {}
    lam = h0e["lam"]
    diag["share_base_lt10_true"] = float((lam < 10).mean())
    # naive threshold 10/min (corrected units, no tuning) on healthy children
    st = window_stat(h0e, Eh0e[1], np.ones(N), "rate")
    na, _ = count_alarms(st < 10, mute)
    diag["thr10_fa_mean_per_h"] = float((na / hrs).mean())
    diag["thr10_share_ge1"] = float((na > 0).mean())
    # calibration-estimate quality
    for k in ("plugin", "eb"):
        r = bl_e[k] / bl_e["oracle"]
        diag[f"rel_err_log_{k}_sd"] = float(np.std(np.log(r)))
        diag[f"rel_bias_{k}"] = float(np.mean(r) - 1)
    res["_diag"] = diag
    return res


# ----------------------------------------------------------------- thinning-bias table
def bias_table(rng):
    rows = []
    for dt, cf in ((33, 0.3), (100, 0.5), (270, 0.5)):
        pit = pi_table(dt, cf)
        msk = DGRID >= 100.0
        pb = np.trapezoid(pit[msk], DGRID[msk]) / 300.0
        k2 = pi_kmin2_mc(dt, cf, rng)
        rows.append((dt, cf, pb, k2))
    return rows


def selfcheck(rng):
    """sanity: simulated detected rate equals lam * p * pibar when no blackouts."""
    sc = Scn(mon=[(270, 0.5, 1.0)], p=0.85)
    out = []
    for lam in (8, 20, 40):
        c_ = []
        for _ in range(200):
            nb = 120
            a, e = sim_session(lam, 0.7, nb * BIN, np.ones(nb, np.int16), sc.TAB, 0.85, 0.0, 0, 1.0, 0.0, rng)
            c_.append(a.sum())
        pred = lam * 0.85 * sc.pibar[1] * (nb * BIN / 60)
        out.append((lam, np.mean(c_), pred))
    # suppression check
    for s_, ramp in ((0.4, 0), (0.4, 60), (0.6, 60)):
        c_ = []
        for _ in range(300):
            nb = 120
            a, e = sim_session(20, 0.7, nb * BIN, np.zeros(nb, np.int16), sc.TAB, 1.0, 0.0, ramp, s_, 0.0, rng)
            c_.append((a[:12].sum(), a[12:].sum()))
        c_ = np.mean(c_, axis=0)
        out.append((f"s={s_} ramp={ramp}: first60s/last9min counts vs 20/min*pibar",
                    c_.tolist(), [20 * sc.pibar[0] * (1 if ramp == 0 else 1) * s_, 20 * s_ * sc.pibar[0] * 9]))
    return out


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    print("SELF CHECK", selfcheck(rng))
    print("BIAS TABLE (dt, cvf, mean P(>=1 frame in blink), P(>=2 frames))", bias_table(rng))
