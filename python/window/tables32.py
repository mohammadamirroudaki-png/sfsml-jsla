import numpy as np, json
from core05 import *
sc = Scenario(N=32); rng = np.random.default_rng(5); N = 32
geo = []
for t in range(100):
    k = t % 2; g0 = Group(sc, k); th = g0.th.copy()
    th[C_] += rng.uniform(-0.7, 0.7, 2)*deg; th[F_] += rng.uniform(-1, 1, 2)*deg
    geo.append((g0, Group(sc, k, th=th, al=g0.al*np.exp(1j*rng.uniform(-np.pi, np.pi, 4)))))
nom = [(Group(sc, k), Group(sc, k)) for k in range(2)]
g = nom[0][1]; print("N=32: oracle gain Vc/C (dB):", np.round(dB(np.diag(g.Vc)/np.diag(g.C)[C_]), 2), " far CRB std (deg):", np.round(np.sqrt(np.diag(g.C)[F_])/deg, 4))
rows = []
for nb_target in [4, 5, 6, 8, 10]:
    for ns in range(3, N-2):
        for l in range(1, ns+1):
            if (N-ns) % l or (N-ns)//l+1 != nb_target: continue
            f = lambda g0, g: g.ratio(extra_from_window(g, window_sinr(ns, g0.sector, g.th[F_]), l))
            vn = max(np.max(dB(f(a, b))) for a, b in nom); vg = np.array([np.max(dB(f(a, b))) for a, b in geo])
            rows.append((nb_target, ns, l, vn, np.median(vg), np.percentile(vg, 90)))
            print("NB=%2d Ns=%2d l=%2d %-11s | nominal %6.2f | median %6.2f  p90 %6.2f dB" % (nb_target, ns, l, "non-overlap" if l == ns else "", vn, np.median(vg), np.percentile(vg, 90)), flush=True)
json.dump(rows, open('tables32.json', 'w'))
