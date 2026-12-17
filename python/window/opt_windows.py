"""Information-optimal windows (plain, exact far nulls), objective = max_i rho_i (same-data far input), oracle nominal geometry.
Parameterization w(theta_f) = P_perp(A_f,s(theta_f)) u  (nulls track the far input; free part u)."""
import numpy as np, json, time, sys
from scipy.optimize import minimize
from core05 import *
sc = Scenario()
def wfun(u, thf, ns):
    Af = sv(thf, ns); w = u - Af@np.linalg.lstsq(Af, u, rcond=None)[0]; return w/np.linalg.norm(w)
def obj(x, g, ns, l):
    u = x[:ns] + 1j*x[ns:]
    if np.linalg.norm(u) < 1e-9: return 1e6
    E = extra_from_window(g, wfun(u, g.th[F_], ns), l)
    try: return float(np.max(dB(g.ratio(E))))
    except np.linalg.LinAlgError: return 1e6
cfgs = [(ns, l) for ns in range(3, 14) for l in range(1, ns+1) if (16-ns)//l+1 >= 4]
out = {}
t0 = time.time()
for ns, l in cfgs:
    for k in range(2):
        g = Group(sc, k); w0 = window_sinr(ns, g.sector, g.th[F_])
        x0 = np.concatenate([w0.real, w0.imag]); f0 = obj(x0, g, ns, l)
        b = minimize(obj, x0, args=(g, ns, l), method='Nelder-Mead', options=dict(maxiter=3000, xatol=1e-7, fatol=1e-7, adaptive=True))
        b = minimize(obj, b.x, args=(g, ns, l), method='Powell', options=dict(maxiter=3000, xtol=1e-7, ftol=1e-9))
        out["%d_%d_%d" % (ns, l, k)] = dict(sinr=f0, opt=float(b.fun), u=list(map(float, b.x)))
        print("Ns=%2d l=%2d group %d: SINR %.3f dB -> optimal %.3f dB  [%.0fs]" % (ns, l, k+1, f0, b.fun, time.time()-t0), flush=True)
        json.dump(out, open('opt_windows.json', 'w'))
print("DONE", flush=True)
