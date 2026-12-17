"""Pipeline Monte Carlo (AR(1) sources, AMUSE with noise-corrected whitening, T=1000, 10 dB) for all estimators of Sec. win."""
import numpy as np, json, sys, time
from scipy.optimize import least_squares
from core05 import *
n = int(sys.argv[1]); seed = int(sys.argv[2]); rng = np.random.default_rng(seed); S2 = float(sys.argv[3]) if len(sys.argv) > 3 else 0.1
s2, T, rho = S2, 1000, np.array([0.7, -0.3]); sc = Scenario(); N = sc.N
G = [Group(sc, k, s2, T) for k in range(2)]
opt = json.load(open('opt_windows.json'))
def wopt(ns, l, k, thf):
    x = np.array(opt["%d_%d_%d" % (ns, l, k)]['u']); u = x[:ns] + 1j*x[ns:]
    Af = sv(thf, ns); w = u - Af@np.linalg.lstsq(Af, u, rcond=None)[0]; return w/np.linalg.norm(w)
kw = dict(method='lm', xtol=1e-12, ftol=1e-12, gtol=1e-12)
def fit(yh, nuis, th0):
    def r(t): x = pperp(np.hstack([sv(t, N), nuis]))@yh; return np.concatenate([x.real, x.imag])
    return least_squares(r, th0, **kw).x
def fit_beam(yh, Ymh, w, l, th0):
    Q = orth(beam_matrix(w, l, N)); z = Q.conj().T@yh; Yb = Q.conj().T@Ymh
    def r(t): x = pperp(np.hstack([Q.conj().T@sv(t, N), Yb]))@z; return np.concatenate([x.real, x.imag])
    return least_squares(r, th0, **kw).x
def gn_step(yh, Ymh, t0, h=1e-7):
    def r(t): x = pperp(np.hstack([sv(t, N), Ymh]))@yh; return np.concatenate([x.real, x.imag])
    J = np.stack([(r(t0+h*np.eye(4)[j]) - r(t0-h*np.eye(4)[j]))/(2*h) for j in range(4)], 1)
    return t0 - np.linalg.lstsq(J, r(t0), rcond=None)[0]
wins = [(12, 1), (8, 2), (6, 2), (7, 3), (4, 4)]
names = ['joint', 'D-same', 'D-ind1', 'D-ind4', 'Dder-ind4'] + ['W%d,%d-same' % c for c in wins] + ['W8,2-ind1', 'O12,1-same', 'O8,2-same', 'GN<-D-ind4', 'GN<-W8,2']
E = {k: {nm: [] for nm in names} for k in range(2)}
t0 = time.time()
for it in range(n):
    w0 = (rng.standard_normal((2, T+200))+1j*rng.standard_normal((2, T+200)))*np.sqrt((1-rho**2)/2)[:, None]
    s = np.zeros_like(w0)
    for t in range(1, T+200): s[:, t] = rho*s[:, t-1] + w0[:, t]
    x = sc.Y@s[:, 200:] + (rng.standard_normal((N, T))+1j*rng.standard_normal((N, T)))*np.sqrt(s2/2)
    R0 = x@x.conj().T/T; lam, U = np.linalg.eigh(R0); Us, ls = U[:, -2:], lam[-2:]; sh = lam[:-2].mean()
    zz = np.diag((ls-sh)**-0.5)@Us.conj().T@x; R1 = zz[:, 1:]@zz[:, :-1].conj().T/(T-1); R1 = (R1+R1.conj().T)/2
    Yh = Us@np.diag((ls-sh)**0.5)@np.linalg.eigh(R1)[1]
    order = [int(np.argmax(np.abs(Yh.conj().T@sc.Y[:, k]))) for k in range(2)]
    for k in range(2):
        g = G[k]; yh = Yh[:, order[k]]; Ymh = Yh[:, [order[1-k]]]; th = g.th
        tj = fit(yh, Ymh, th); E[k]['joint'].append(tj - th)
        Lf = np.linalg.cholesky(g.C[np.ix_(F_, F_)])
        far = {'same': tj[F_], 'ind1': th[F_] + Lf@rng.standard_normal(2), 'ind4': th[F_] + 2*Lf@rng.standard_normal(2)}
        for m, key in [('same', 'D-same'), ('ind1', 'D-ind1'), ('ind4', 'D-ind4')]:
            tc = fit(yh, np.hstack([Ymh, sv(far[m], N)]), th[C_]); E[k][key].append(tc - th[C_])
            if m == 'ind4': tD4 = tc
        tc = fit(yh, np.hstack([Ymh, sv(far['ind4'], N), dsv(far['ind4'], N)]), th[C_]); E[k]['Dder-ind4'].append(tc - th[C_])
        for c in wins:
            tc = fit_beam(yh, Ymh, window_sinr(c[0], g.sector, far['same']), c[1], th[C_]); E[k]['W%d,%d-same' % c].append(tc - th[C_])
            if c == (8, 2): tW82 = tc
        tc = fit_beam(yh, Ymh, window_sinr(8, g.sector, far['ind1']), 2, th[C_]); E[k]['W8,2-ind1'].append(tc - th[C_])
        for c, key in [((12, 1), 'O12,1-same'), ((8, 2), 'O8,2-same')]:
            tc = fit_beam(yh, Ymh, wopt(c[0], c[1], k, far['same']), c[1], th[C_]); E[k][key].append(tc - th[C_])
        E[k]['GN<-D-ind4'].append(gn_step(yh, Ymh, np.concatenate([tD4, far['ind4']]))[C_] - th[C_])
        E[k]['GN<-W8,2'].append(gn_step(yh, Ymh, np.concatenate([tW82, far['same']]))[C_] - th[C_])
    if it % 50 == 0: print(it, "%.0fs" % (time.time()-t0), flush=True)
res = {}
for k in range(2):
    res[k] = {nm: np.mean(np.array(v)**2, 0)[:2].tolist() if nm != 'joint' else np.mean(np.array(v)**2, 0)[C_].tolist() for nm, v in E[k].items()}
json.dump(res, open('mc_pipe05_%d_%d_%g.json' % (n, seed, s2), 'w'), indent=1)
print("DONE", flush=True)
