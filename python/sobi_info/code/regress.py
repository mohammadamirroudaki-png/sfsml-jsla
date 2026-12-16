import numpy as np
from core import *
np.set_printoptions(precision=4, suppress=True, linewidth=150)
m = Model(centers=(-3, 3), snr_db=10)
print('CRB_X std (expect [3.4932 3.481 1.4661 2.7832 4.7594 4.2637 2.0315 2.1317]):', np.sqrt(theta_crb_diag(J_full(m), 8))/rad)
m0 = Model(centers=(-3, 3), snr_db=0)
Om, D, sel = stats_setup(m0, 1); Jr = info(D, Om)
G, w0 = sobi_jacobian(m0, 1, sel); Jo = info(G@D, G@Om@G.T)
dSN = J_SN_closed(m0, Xi_window(m0, [-1, 0, 1]))-J_SN_closed(m0, Xi_window(m0, [0]))
def F(J, drop=()):
    keep = [p for p in range(J.shape[0]) if p not in drop]
    return np.linalg.inv(np.linalg.inv(J[np.ix_(keep, keep)])[:8, :8])
Fo = F(Jo, m0.idx_rho); Fp = F(Jr-dSN)
print('AMUSE identity rel err (expect ~3.9e-11):', np.abs(Fo-Fp).max()/np.abs(Fo).max())
U, Us, Un = eig_basis(m0); Om2, D2, sel2 = stats_setup(m0, 1, U=U); lab = block_labels(16, 2, 1, sel2)
Jb = info(D2[lab == 'SN'], Om2[np.ix_(lab == 'SN', lab == 'SN')])
print('SN closed form vs Bartlett (expect ~1e-15):', np.abs(J_SN_closed(m0, Xi_window(m0, [-1, 0, 1]))-Jb).max()/np.abs(Jb).max())
