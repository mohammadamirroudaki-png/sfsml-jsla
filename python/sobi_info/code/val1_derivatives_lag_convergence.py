import numpy as np, time
from core import *
np.set_printoptions(precision=4, suppress=True, linewidth=150)
# (a) analytic derivatives
m = Model(centers=(-20, 20), snr_db=10, rho_unknown=True)
phi = pack(m)
for tau in (0, 1, 2):
    dR = m.dR(tau); err = 0
    for p in range(m.npar):
        h = 1e-6*max(1, abs(phi[p])); e = np.zeros_like(phi); e[p] = h
        fd = (R_phi(m, phi+e, tau)-R_phi(m, phi-e, tau))/(2*h)
        err = max(err, np.abs(fd-dR[p]).max()/max(1e-12, np.abs(dR[p]).max()))
    print('tau', tau, 'max rel err analytic dR vs FD:', err)
# (b) reproduce previous (rho known) CRB_X at Delta=40
mk = Model(centers=(-20, 20), snr_db=10, rho_unknown=False)
JX = J_full(mk)
print('CRB_X std deg*sqrtT (rho known), Delta=40:', np.sqrt(np.diag(np.linalg.inv(JX))[:8])/rad)
# (c) J_r(L) -> J_X, rho unknown, main scenario Delta=6
m = Model(centers=(-3, 3), snr_db=10, rho_unknown=True)
JX = J_full(m)
print('CRB_X (rho unknown) Delta=6:', np.sqrt(np.diag(np.linalg.inv(JX))[:8])/rad)
for L in (0, 1, 2, 3, 5):
    t0 = time.time()
    Om, D, sel = stats_setup(m, L)
    Jr = info(D, Om)
    drop = m.idx_rho if L == 0 else []          # rho carries no information in R(0) alone
    cr = theta_crb_diag(Jr, 8, drop=drop); cx = theta_crb_diag(JX, 8)
    ev = np.linalg.eigvalsh(JX-Jr)
    print(f'L={L}: CRB_r std', np.sqrt(cr)/rad, ' loss vs X (dB) max %.2e' % (10*np.log10(cr/cx)).max(), ' min eig(JX-Jr)/||JX|| %.1e' % (ev.min()/np.abs(JX).max()), '%.1fs' % (time.time()-t0))
