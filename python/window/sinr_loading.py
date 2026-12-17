"""SINR window with loading lam: (a) ||w_lam - w_0|| = O(lam) and leakage O(lam); (b) asymptotic bias with fixed lam;
(c) bias^2/C grows like T for fixed lam, vanishes for lam = sigma_e^2."""
import numpy as np
from core05 import *
sc = Scenario()
def bias_and_ratio(g, ns, l, lam):
    """window designed at the true far angles with loading lam (powers |alpha_f|^2); returns (bias vector, rho incl. bias)."""
    w = window_sinr(ns, g.sector, g.th[F_], Pf=np.abs(g.al[F_])**2, lam=lam)
    B = beam_matrix(w, l, g.N); Sp = discarded(B)                       # S^perp (does not contain A_f exactly)
    Z = np.hstack([g.A[:, C_], g.Ym, Sp]); Pi = pperp(Z); Dc = g.Dd[:, C_]
    Hw = np.real(Dc.conj().T@Pi@Dc)
    PS = np.eye(g.N) - Sp@Sp.conj().T; leak = PS@(g.A[:, F_]@g.al[F_])   # far signal not absorbed by S^perp
    b = np.linalg.solve(Hw, np.real(Dc.conj().T@Pi@leak))
    return b, np.linalg.norm(leak), w
for k in [0]:
    g = Group(sc, k); w0 = window_sinr(12, g.sector, g.th[F_])
    print("(a) O(lam) behaviour, Ns=12, l=1, group 1:")
    for lam in [1e-1, 1e-2, 1e-3, 1e-4, 1e-5]:
        b, lk, w = bias_and_ratio(g, 12, 1, lam)
        print("   lam=%.0e: ||w_lam - w_0|| = %.2e   ||leakage|| = %.2e   |bias| (deg) = %s" % (lam, np.linalg.norm(w - w0*np.exp(1j*np.angle(np.vdot(w0, w)))), lk, np.round(np.abs(b)/deg, 5)))
print("(b,c) bias^2 / C (first order) for loading = element noise sigma^2 = 0.1 (fixed) vs loading = sigma_e^2 = sigma^2 gamma/T:")
for (ns, l) in [(12, 1), (8, 2), (6, 2)]:
    for T in [1e3, 1e4, 1e5]:
        out = []
        for k in range(2):
            g = Group(sc, k, T=T)
            b1, _, _ = bias_and_ratio(g, ns, l, 0.1); b2, _, _ = bias_and_ratio(g, ns, l, g.se2)
            Cc = np.diag(g.C)[C_]; out.append((np.max(b1**2/Cc), np.max(b2**2/Cc)))
        print("   (Ns,l)=(%2d,%d) T=%.0e: fixed loading 0.1 -> max bias^2/C = %9.3g | loading sigma_e^2 -> %.2e" % (ns, l, T, max(o[0] for o in out), max(o[1] for o in out)))
