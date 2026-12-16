"""(A) complex AR coefficients (Doppler): Theorem 4(c) for a non-efficient in-subspace stage and the O(SNR^-1) rate of Theorem 5(a);
   (B) K=3 groups: exact AMUSE identity of Theorem 4(d) and the O(SNR^-2) rate."""
import numpy as np, time, pickle
from core import *
K3 = []
np.set_printoptions(precision=3, suppress=True, linewidth=160)
def thetaF(J, drop=()):
    keep = [p for p in range(J.shape[0]) if p not in drop]
    return np.linalg.inv(np.linalg.inv(J[np.ix_(keep, keep)])[:8 if J.shape[0] < 40 else None, :8 if J.shape[0] < 40 else None])
print('(A) complex rho = (0.7 e^{j0.6}, 0.6 e^{-j0.9}), Delta=6 deg, L=1 (Hermitian-part AMUSE)')
RHO = (0.7*np.exp(0.6j), 0.6*np.exp(-0.9j))
for snr in (0, 10, 20, 30):
    t0 = time.time()
    m = Model(centers=(-3, 3), snr_db=snr, rhos=RHO)
    JX = J_full(m); s = sobi_info(m, 1)
    drop = m.idx_rho; keep = [p for p in range(m.npar) if p not in drop]
    X0, X1 = Xi_window(m, [0]), Xi_window(m, [-1, 0, 1])
    Jpred = schur_drop(s['Jr']-J_SN_closed(m, X1-X0), drop)          # J_r(1) - lagged SN info, rho as nuisance
    JS = s['Jo'][np.ix_(keep, keep)]                                    # SOBI output (no rho information)
    gap = Jpred-JS; d = 1/np.sqrt(np.diag(JS)); ev = np.linalg.eigvalsh(gap*np.outer(d, d))
    cX = theta_crb_diag(JX, 8); cS = np.diag(np.linalg.inv(JS))[:8]; cP = np.diag(np.linalg.inv(Jpred))[:8]
    print(f'  SNR={snr:2d}: rel CRB increase AMUSE vs X (max) = {(cS/cX-1).max():.2e} | in-subspace inefficiency (pred vs SOBI) = {(cS/cP-1).max():.2e} | eig(gap, scaled) in [{ev.min():+.1e}, {ev.max():.1e}] | rhoCols {np.abs(s["GD"][:, drop]).max()/np.abs(s["GD"]).max():.0e} ({time.time()-t0:.0f}s)', flush=True)
print('(B) K=3 groups, real rho = (0.7,-0.3,0.2), centers (-6,0,6) deg, AMUSE')
A3 = np.vstack([ALPHA_DEFAULT, [1, .6*np.exp(2.0j), .45*np.exp(-.4j), .35*np.exp(1.1j)]])
for snr in (0, 10, 20, 30):
    t0 = time.time()
    m = Model(centers=(-6, 0, 6), snr_db=snr, rhos=(0.7, -0.3, 0.2), alpha=A3)
    JX = J_full(m); s = sobi_info(m, 1)
    drop = m.idx_rho; keep = [p for p in range(m.npar) if p not in drop]
    X0, X1 = Xi_window(m, [0]), Xi_window(m, [-1, 0, 1])
    Jpred = schur_drop(s['Jr']-J_SN_closed(m, X1-X0), drop); JS = s['Jo'][np.ix_(keep, keep)]
    nth = m.nth
    Fp = np.linalg.inv(np.linalg.inv(Jpred)[:nth, :nth]); Fo = np.linalg.inv(np.linalg.inv(JS)[:nth, :nth])
    cX = theta_crb_diag(JX, nth); cS = np.diag(np.linalg.inv(JS))[:nth]
    K3.append(dict(snr=snr, ident=np.abs(Fo-Fp).max()/np.abs(Fo).max(), loss=(cS/cX-1).max(), eps=eps_SN(m)))
    print(f'  SNR={snr:2d}: theta-FIM rel diff (SOBI-FD vs closed form J_r(1)-J_SN(Xi1-Xi0)) = {np.abs(Fo-Fp).max()/np.abs(Fo).max():.1e} | rel CRB increase vs X (max over 12 angles) = {(cS/cX-1).max():.2e} | eps_SN = {eps_SN(m):.2e} ({time.time()-t0:.0f}s)', flush=True)
pickle.dump(K3, open('k3.pkl', 'wb'))
