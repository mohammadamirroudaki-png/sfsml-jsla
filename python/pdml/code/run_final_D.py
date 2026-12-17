import numpy as np
from scipy.optimize import brentq
from core import Scen
from final import Fixed, exact, db
out = []
for lab, kw in [("main (Delta=6)", {}), ("Delta=12", dict(Delta=12)), ("Delta=3", dict(Delta=3)),
                ("Doppler", dict(rho=(0.7*np.exp(0.6j), 0.6*np.exp(-0.9j)))), ("K=3", dict(centers=(-6., 0., 6.), rho=(0.7, -0.3, 0.2)))]:
    F = Fixed(Scen(snr=10, **kw)); g, lam, kmax = F.g.max(), F.lamB, F.kap.max()
    print(f"--- {lab}: kappa_max={kmax:.3f}, max[G^-1]_kk={g:.4f}, lambda_B={lam:.3f}")
    for d in [0.1, 0.5, 1.0]:
        q = 10**(d/10)
        f_ex = lambda s: db(exact(Scen(snr=s, **kw), F)['act'].max())-d
        f_c1 = lambda s: db(F.c1(10**(-s/10)).max())-d
        f_c3 = lambda s: db(F.c3(10**(-s/10)).max())-d
        s_ex, s_c1, s_c3 = brentq(f_ex, -20, 80, xtol=1e-3), brentq(f_c1, -20, 80, xtol=1e-3), brentq(f_c3, -20, 80, xtol=1e-3)
        s_fo = 10*np.log10(kmax/(q-1))
        e0 = (np.sqrt((g+lam)**2+4*g*lam*(q-1))-(g+lam))/(2*g*lam); s_c0 = -10*np.log10(e0)
        print(f"  tol {d:3.1f} dB: required SNR  exact {s_ex:6.2f} | cert c3 {s_c3:6.2f} | cert c1 {s_c1:6.2f} | closed-form scalar {s_c0:6.2f} | first-order {s_fo:6.2f} dB")
        out.append([lab, d, s_ex, s_c3, s_c1, s_c0, s_fo])
import json; json.dump(out, open('../logs/thresholds.json', 'w'), indent=1)
