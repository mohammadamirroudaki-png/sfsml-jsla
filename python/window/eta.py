"""Information loss eta_i = [H_W^{-1}]_ii / [H_cc^{-1}]_ii (far angles known: pure data-reduction loss) and error ratio rho_i (same-data far input)."""
import numpy as np, json
from core05 import *
sc = Scenario(); rng = np.random.default_rng(11); opt = json.load(open('opt_windows.json'))
geos = []
for t in range(200):
    k = t % 2; g0 = Group(sc, k); th = g0.th.copy()
    th[C_] += rng.uniform(-0.7, 0.7, 2)*deg; th[F_] += rng.uniform(-1, 1, 2)*deg
    geos.append((k, g0, Group(sc, k, th=th, al=g0.al*np.exp(1j*rng.uniform(-np.pi, np.pi, 4)))))
def eta(g, E):
    Hw, _, _ = g.reduced(E); return np.diag(np.linalg.inv(Hw))/np.diag(np.linalg.inv(g.Hcc))
def wfrozen(ns, l, k, thf):
    x = np.array(opt["%d_%d_%d" % (ns, l, k)]['u']); u = x[:ns] + 1j*x[ns:]
    Af = sv(thf, ns); w = u - Af@np.linalg.lstsq(Af, u, rcond=None)[0]; return w/np.linalg.norm(w)
out = {}
print("Ns  l NB | SINR: eta nom / med / p90 | frozen-opt: eta med / p90   (dB; eta = pure information loss, far angles known)")
for ns, l in [(3, 1), (4, 1), (6, 1), (8, 1), (10, 1), (12, 1), (13, 1), (5, 2), (6, 2), (8, 2), (10, 2), (7, 3), (3, 3), (4, 4)]:
    nom = max(np.max(dB(eta(Group(sc, k), extra_from_window(Group(sc, k), window_sinr(ns, Group(sc, k).sector, Group(sc, k).th[F_]), l)))) for k in range(2))
    v = np.array([np.max(dB(eta(g, extra_from_window(g, window_sinr(ns, g0.sector, g.th[F_]), l)))) for k, g0, g in geos])
    has = "%d_%d_0" % (ns, l) in opt
    vf = np.array([np.max(dB(eta(g, extra_from_window(g, wfrozen(ns, l, k, g.th[F_]), l)))) for k, g0, g in geos]) if has else np.array([np.nan])
    out["%d_%d" % (ns, l)] = dict(nom=float(nom), med=float(np.median(v)), p90=float(np.percentile(v, 90)), fmed=float(np.median(vf)), fp90=float(np.percentile(vf, 90)))
    print("%2d %2d %2d | %6.2f %6.2f %6.2f | %6.2f %6.2f" % (ns, l, (16-ns)//l+1, nom, np.median(v), np.percentile(v, 90), np.median(vf), np.percentile(vf, 90)))
json.dump(out, open('eta.json', 'w'))
