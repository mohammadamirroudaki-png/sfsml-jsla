import numpy as np, json
from core05 import *
sc = Scenario(); rng = np.random.default_rng(11); opt = json.load(open('opt_windows.json')); tab = json.load(open('tables.json'))
geos = []
for t in range(200):
    k = t % 2; g0 = Group(sc, k); th = g0.th.copy()
    th[C_] += rng.uniform(-0.7, 0.7, 2)*deg; th[F_] += rng.uniform(-1, 1, 2)*deg
    geos.append((k, g0, Group(sc, k, th=th, al=g0.al*np.exp(1j*rng.uniform(-np.pi, np.pi, 4)))))
def wfrozen(ns, l, k, thf):
    x = np.array(opt["%d_%d_%d" % (ns, l, k)]['u']); u = x[:ns] + 1j*x[ns:]
    Af = sv(thf, ns); w = u - Af@np.linalg.lstsq(Af, u, rcond=None)[0]; return w/np.linalg.norm(w)
print("same 200 geometries as tables.json; window free part frozen at its nominal optimum, nulls track the far angles")
out = {}
for ns, l in [(13, 1), (12, 1), (10, 1), (8, 1), (10, 2), (8, 2), (6, 2), (7, 3), (4, 4)]:
    v = np.array([np.max(dB(g.ratio(extra_from_window(g, wfrozen(ns, l, k, g.th[F_]), l)))) for k, g0, g in geos])
    s = [r for r in tab['windows'] if r['ns'] == ns and r['l'] == l and r['kind'] == 'plain'][0]
    out["%d_%d" % (ns, l)] = dict(med=float(np.median(v)), p90=float(np.percentile(v, 90)))
    print("Ns=%2d l=%d NB=%2d | SINR window: median %5.2f p90 %5.2f | frozen optimal: median %5.2f p90 %5.2f dB" % (ns, l, (16-ns)//l+1, s['med'], s['p90'], np.median(v), np.percentile(v, 90)))
json.dump(out, open('opt_robust.json', 'w'))
