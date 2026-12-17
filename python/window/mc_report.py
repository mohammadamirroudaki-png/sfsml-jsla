import numpy as np, json, sys
from core05 import *
res = json.load(open(sys.argv[1])); n = int(sys.argv[1].split('_')[2]); s2 = float(sys.argv[2]) if len(sys.argv) > 2 else 0.1
sc = Scenario(); opt = json.load(open('opt_windows.json'))
def wopt(ns, l, k, thf):
    x = np.array(opt["%d_%d_%d" % (ns, l, k)]['u']); u = x[:ns] + 1j*x[ns:]
    Af = sv(thf, ns); w = u - Af@np.linalg.lstsq(Af, u, rcond=None)[0]; return w/np.linalg.norm(w)
print("pipeline MC (AMUSE, T=1000, SNR=%.0f dB), n=%d per group; ratios to theory C_k (dB) per near angle; s.e. of a ratio ~ %.2f dB" % (10*np.log10(1/s2), n, 10*np.log10(1+np.sqrt(2/n))))
for k in range(2):
    g = Group(sc, k, s2); Cc = np.diag(g.C)[C_]; r = {nm: np.array(v) for nm, v in res[str(k)].items()}
    th = {'joint': np.ones(2), 'D-same': g.ratio(None), 'D-ind1': g.ratio(None, 'ind'), 'D-ind4': g.ratio(None, 'ind', 4*g.C[np.ix_(F_, F_)]),
          'Dder-ind4': g.ratio(orth(pperp(g.A[:, F_])@dsv(g.th[F_], g.N)))}
    for c in [(12, 1), (8, 2), (6, 2), (7, 3), (4, 4)]:
        th['W%d,%d-same' % c] = g.ratio(extra_from_window(g, window_sinr(c[0], g.sector, g.th[F_]), c[1]))
    th['W8,2-ind1'] = g.ratio(extra_from_window(g, window_sinr(8, g.sector, g.th[F_]), 2), 'ind')
    for c, key in [((12, 1), 'O12,1-same'), ((8, 2), 'O8,2-same')]:
        th[key] = g.ratio(extra_from_window(g, wopt(c[0], c[1], k, g.th[F_]), c[1]))
    th['GN<-D-ind4'] = np.ones(2); th['GN<-W8,2'] = np.ones(2)
    print("group %d" % (k+1))
    for nm in r:
        mc = r[nm]/Cc; print("  %-12s theory %s | MC %s | MC/theory %s" % (nm, np.round(dB(th[nm]), 2), np.round(dB(mc), 2), np.round(mc/th[nm], 3)))
