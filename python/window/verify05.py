"""Independent numerical checks of every identity used in Sec. win (machine-precision checks)."""
import numpy as np
from scipy.optimize import least_squares
from core05 import *
rng = np.random.default_rng(3); sc = Scenario(); N = sc.N
cn = lambda *s: rng.standard_normal(s) + 1j*rng.standard_normal(s)
# V1 nuisance identity (Lemma win-nuis): any full-rank B
err = 0
for t in range(200):
    nb = int(rng.integers(2, 15)); B = cn(N, nb); X = cn(N, int(rng.integers(1, min(nb, 5)))); x = cn(N)
    Q = orth(B); Sp = null_basis(B)
    lhs = np.linalg.norm(pperp(Q.conj().T@X)@(Q.conj().T@x)); rhs = np.linalg.norm(pperp(np.hstack([X, Sp]))@x)
    err = max(err, abs(lhs-rhs)/rhs)
print("V1 beamspace = full space with S^perp as nuisance: max rel. error %.1e (200 random cases)" % err)
# V2 window subspace lemma
g = Group(sc, 0); thf = g.th[F_]; e2 = e3 = e4 = 0; rk = True
for ns in range(3, 14):
    for l in range(1, ns+1):
        nb = (N-ns)//l+1
        w = cn(ns); rk &= np.linalg.matrix_rank(beam_matrix(w, l, N)) == nb
        w = window_sinr(ns, g.sector, thf); B = beam_matrix(w, l, N)
        e2 = max(e2, np.abs(B.conj().T@sv(thf, N)).max())
        if ns >= 5:
            wd = window_sinr(ns, g.sector, thf, double=True); Bd = beam_matrix(wd, l, N)
            e3 = max(e3, np.abs(Bd.conj().T@dsv(thf, N)).max())
print("V2a full column rank for random windows, all (Ns,l): %s" % rk)
print("V2b exact-null windows: max |B^H a(theta_f)| = %.1e ;  V2c double nulls: max |B^H a'(theta_f)| = %.1e" % (e2, e3))
for ns in [5, 8, 12]:   # D=1 zero characterization
    w = window_sinr(ns, g.sector, thf); z = np.roots(np.conj(w)[::-1]); V = np.stack([zi**np.arange(N) for zi in z], 1)
    e4 = max(e4, np.linalg.norm(orth(V)@orth(V).conj().T - (np.eye(N) - orth(beam_matrix(w, 1, N))@orth(beam_matrix(w, 1, N)).conj().T)))
print("V2d l=1: S^perp = span{v(z_j)} over the window zeros: max projector error %.1e" % e4)
e5 = 0
for ns in [4, 6, 8]:
    w = cn(ns)
    for l1, l2 in [(1, 2), (1, 3), (2, 4), (1, ns)]:
        if l2 > ns: continue
        P1 = orth(beam_matrix(w, l1, N)); P2 = orth(beam_matrix(w, l2, N))
        e5 = max(e5, np.linalg.norm(P2 - P1@(P1.conj().T@P2)))
print("V2e nesting S_{l'} in S_l for l | l': max residual %.1e" % e5)
# V3 exact (nonlinear, finite-sample) equivalences
kw = dict(method='lm', xtol=1e-15, ftol=1e-15, gtol=1e-15)
def fit(yh, nuis, th0):
    def r(t): x = pperp(np.hstack([sv(t, N), nuis]))@yh; return np.concatenate([x.real, x.imag])
    return least_squares(r, th0, **kw).x
d1 = d2 = 0
for t in range(20):
    k = t % 2; g = Group(sc, k); e = cn(N)*np.sqrt(g.se2/2); yh = sc.Y[:, k] + 0.3*g.Ym[:, 0] + e
    tj = fit(yh, g.Ym, g.th); tc = fit(yh, np.hstack([g.Ym, sv(tj[F_], N)]), g.th[C_]); d1 = max(d1, np.abs(tc - tj[C_]).max()/deg)
    w = window_sinr(8, g.sector, tj[F_]); Q = orth(beam_matrix(w, 2, N)); Sp = null_basis(beam_matrix(w, 2, N))
    def rb(t): x = pperp(np.hstack([Q.conj().T@sv(t, N), Q.conj().T@g.Ym]))@(Q.conj().T@yh); return np.concatenate([x.real, x.imag])
    tb = least_squares(rb, g.th[C_], **kw).x; tf = fit(yh, np.hstack([g.Ym, Sp]), g.th[C_]); d2 = max(d2, np.abs(tb - tf).max()/deg)
print("V3a direct injection with joint-PDML far input == joint PDML (near angles): max |diff| %.1e deg (20 noisy cases)" % d1)
print("V3b whitened beamspace PDML == full-space PDML with S^perp nuisance: max |diff| %.1e deg" % d2)
# V4 first-order maps vs numerical Jacobian of the actual nonlinear estimators (noise-free point, data perturbations)
for name, ns, l in [("direct", None, None), ("window(8,2)", 8, 2), ("window(12,1)", 12, 1)]:
    k = 0; g = Group(sc, k); y0 = sc.Y[:, k]; h = 1e-7
    def est(yh):
        tj = fit(yh, g.Ym, g.th)
        if ns is None: return fit(yh, np.hstack([g.Ym, sv(tj[F_], N)]), g.th[C_])
        w = window_sinr(ns, g.sector, tj[F_]); return fit(yh, np.hstack([g.Ym, null_basis(beam_matrix(w, l, N))]), g.th[C_])
    Jn = np.zeros((2, 2*N))
    for j in range(2*N):
        d = np.zeros(N, complex); d[j % N] = h*(1 if j < N else 1j)
        Jn[:, j] = (est(y0 + d) - est(y0 - d))/(2*h)
    E = None if ns is None else extra_from_window(g, window_sinr(ns, g.sector, g.th[F_]), l)
    Hw, Rn, Kw = g.reduced(E); Ga = np.linalg.solve(Hw, Rn.T - Kw@g.Gjoint[F_, :])
    print("V4 %-12s analytic first-order map vs numerical Jacobian of the nonlinear estimator: rel. error %.1e" % (name, np.abs(Ga-Jn).max()/np.abs(Ga).max()))
# V5 Schur identity and V6 Gauss-Markov decomposition
g = Group(sc, 0); e5 = np.abs(g.Vc + g.K@g.C[np.ix_(F_, F_)]@g.K.T - g.C[np.ix_(C_, C_)]).max()/np.abs(g.C).max()
E = extra_from_window(g, window_sinr(12, g.sector, g.th[F_]), 1); Hw, Rn, Kw = g.reduced(E)
Gw = np.linalg.solve(Hw, Rn.T - Kw@g.Gjoint[F_, :]); Gj = g.Gjoint[C_, :]
print("V5 Schur identity Vc + K C_ff K^T = C_cc: rel. error %.1e" % e5)
print("V6 Gauss-Markov: (Gw-Gj) Gj^T = 0 -> %.1e ;  Sigma_W - C_cc = (s2/2)(Gw-Gj)(Gw-Gj)^T -> rel. error %.1e" % (
      np.abs((Gw-Gj)@Gj.T).max()/np.abs(Gj@Gj.T).max(), np.abs(g.se2/2*(Gw@Gw.T - Gj@Gj.T) - g.se2/2*(Gw-Gj)@(Gw-Gj).T).max()/np.abs(g.se2/2*Gj@Gj.T).max()))
# V7 single path, non-overlap uniform window
a0, ad = sv(0.0, N), dsv(0.0, N); full = np.real(ad.conj().T@pperp(a0)@ad)[0, 0]; e7 = 0
for ns in [2, 4, 8]:
    Q = orth(beam_matrix(np.ones(ns, complex), ns, N)); at, adt = Q.conj().T@a0, Q.conj().T@ad
    e7 = max(e7, abs(full/np.real(adt.conj().T@pperp(at)@adt)[0, 0] - (N**2-1)/(N**2-ns**2)))
print("V7 single-path non-overlap closed form (N^2-1)/(N^2-Ns^2): max abs error %.1e" % e7)
