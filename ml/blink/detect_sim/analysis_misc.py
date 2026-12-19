"""Analytic side-calculations (assumption-driven)."""
import numpy as np
from scipy import stats
m=20.5
for cv in (0.512, 0.3):
    s2=np.log1p(cv**2); mu=np.log(m)-s2/2; sd=np.sqrt(s2)
    ln=lambda x: stats.norm.cdf((np.log(x)-mu)/sd)
    k=1/cv**2; gm=lambda x: stats.gamma.cdf(x,k,scale=m/k)
    print(f"CV_between={cv}: P(base<10): lognormal {ln(10):.3f} gamma {gm(10):.3f} | P(base<8.2) {ln(8.2):.3f}/{gm(8.2):.3f} | P(base<12.3) {ln(12.3):.3f}/{gm(12.3):.3f}")
# ambiguity: a child at baseline b suppressed to s*b looks like a healthy child with baseline s*b
for cv in (0.512,):
    s2=np.log1p(cv**2); mu=np.log(m)-s2/2; sd=np.sqrt(s2)
    for s in (0.4,0.6):
        # fraction of suppressed children whose suppressed rate exceeds the 5th percentile of healthy rates
        rng=np.random.default_rng(0); b=rng.lognormal(mu,sd,200000)
        thr=np.percentile(b,5)
        print(f"s={s}: 5th pct of healthy={thr:.1f}/min; share of suppressed children with TRUE rate below it = {(s*b<thr).mean():.2f}")
# thinning bias table: observed/true = p * pibar(dt) (* (1-blackout fraction) if wall-clock denominator)
pibar={33:1.0,100:0.973,270:0.728}; k2={33:1.0,100:0.777,270:0.182}
print("naive observed/true rate (>=1 frame rule) and (>=2 frames rule, p=.85):")
for dt in (33,100,270):
    row=[f"{p*pibar[dt]:.2f}" for p in (0.7,0.85,0.95)]
    print(dt, row, "with 9.5% blackout wall-clock:", [f"{p*pibar[dt]*0.905:.2f}" for p in (0.7,0.85,0.95)], " >=2 frames:", f"{0.85*k2[dt]:.2f}")
# oracle CUSUM KL rates
for lam in (8,12,20,30):
    for s in (0.4,0.6):
        kl=lam*(s*np.log(s)-s+1)  # nats/min, Poisson, true s vs reference 1
        print(f"lam={lam} s={s}: KL={kl:.2f} nats/min -> approx delay at h=ln(60min*12 bins...)~7: {7/kl:.1f} min")
