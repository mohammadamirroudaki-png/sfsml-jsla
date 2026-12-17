import numpy as np, json
from core05 import *
sc = Scenario(); rng = np.random.default_rng(11)
def geos(n):
    out = []
    for t in range(n):
        k = t % 2; g0 = Group(sc, k); th = g0.th.copy()
        th[C_] += rng.uniform(-0.7, 0.7, 2)*deg; th[F_] += rng.uniform(-1, 1, 2)*deg
        out.append((g0, Group(sc, k, th=th, al=g0.al*np.exp(1j*rng.uniform(-np.pi, np.pi, 4)))))
    return out
nom = [(Group(sc, k), Group(sc, k)) for k in range(2)]; G200 = geos(200)
def stats(fun, gl):
    vals = np.array([np.max(dB(fun(g0, g))) for g0, g in gl]); return vals
res = {}
# direct injection: plain (same-data, indep lam=1,4) and derivative-augmented (any input)
dp = lambda g0, g: g.ratio(None, 'same')
di1 = lambda g0, g: g.ratio(None, 'ind')
di4 = lambda g0, g: g.ratio(None, 'ind', 4*g.C[np.ix_(F_, F_)])
dd = lambda g0, g: g.ratio(orth(pperp(g.A[:, F_])@dsv(g.th[F_], g.N)), 'same')   # E = derivative directions: transfer is zero
for name, f in [("direct-plain same-data", dp), ("direct-plain indep l=1", di1), ("direct-plain indep l=4", di4), ("direct+deriv (any input)", dd)]:
    v0 = stats(f, nom); v = stats(f, G200)
    res[name] = dict(nominal=float(v0.max()), median=float(np.median(v)), p90=float(np.percentile(v, 90)), mx=float(v.max()))
    print("%-26s nominal %6.2f | median %6.2f  p90 %6.2f  max %6.2f dB" % (name, v0.max(), np.median(v), np.percentile(v, 90), v.max()))
# oracle-known far angles (lower bound on any far-path removal)
v = stats(lambda g0, g: np.diag(g.Vc)/np.diag(g.C)[C_], G200)
print("oracle far known (Vc/C): median %.2f dB" % np.median(v))
# windows
rows = []
for ns in range(3, 14):
    for l in range(1, ns+1):
        nb = (16-ns)//l + 1
        if nb < 4: continue
        cov = (nb-1)*l + ns
        for kind in ["plain", "robust"]:
            if kind == "robust" and ns < 5: continue
            dbl = kind == "robust"
            f_same = lambda g0, g: g.ratio(extra_from_window(g, window_sinr(ns, g0.sector, g.th[F_], double=dbl), l), 'same')
            f_ind = lambda g0, g: g.ratio(extra_from_window(g, window_sinr(ns, g0.sector, g.th[F_], double=dbl), l), 'ind')
            vn = stats(f_same, nom); vg = stats(f_same, G200); vi = stats(f_ind, nom); vig = stats(f_ind, G200)
            rows.append(dict(ns=ns, l=l, nb=nb, cov=cov, kind=kind, nom=float(vn.max()), med=float(np.median(vg)), p90=float(np.percentile(vg, 90)),
                             nom_ind=float(vi.max()), med_ind=float(np.median(vig)), p90_ind=float(np.percentile(vig, 90))))
            r = rows[-1]
            print("Ns=%2d l=%2d NB=%2d cov=%2d %-6s | same-data: nom %6.2f med %6.2f p90 %6.2f | indep(l=1): nom %6.2f med %6.2f p90 %6.2f" %
                  (ns, l, nb, cov, kind, r['nom'], r['med'], r['p90'], r['nom_ind'], r['med_ind'], r['p90_ind']))
json.dump(dict(direct=res, windows=rows), open('tables.json', 'w'), indent=1)
