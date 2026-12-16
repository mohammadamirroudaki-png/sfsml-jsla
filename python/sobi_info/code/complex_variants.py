"""Doppler (complex AR(1)) sources: Hermitian-part AMUSE vs AMUSE that also jointly diagonalizes the anti-Hermitian part."""
import numpy as np, time, pickle
from core import *
res = []
RHO = (0.7*np.exp(0.6j), 0.6*np.exp(-0.9j))
print('SNR | Herm-part AMUSE vs X | Herm+antiHerm JD vs X | J_r(1) vs X | eps_SN  (relative CRB increase, max over 8 angles)')
for snr in (0, 10, 20, 30):
    t0 = time.time()
    m = Model(centers=(-3, 3), snr_db=snr, rhos=RHO)
    JX = J_full(m); cX = theta_crb_diag(JX, 8)
    s1 = sobi_info(m, 1); s2 = sobi_info(m, 1, use_antiherm=True)
    c1 = theta_crb_diag(s1['Jo'], 8, drop=m.idx_rho); c2 = theta_crb_diag(s2['Jo'], 8, drop=m.idx_rho); cr = theta_crb_diag(s1['Jr'], 8)
    res.append(dict(snr=snr, herm=(c1/cX-1).max(), full=(c2/cX-1).max(), r1=(cr/cX-1).max(), eps=eps_SN(m)))
    print(f'{snr:3d} | {(c1/cX-1).max():.2e} | {(c2/cX-1).max():.2e} | {(cr/cX-1).max():.2e} | {eps_SN(m):.2e}  ({time.time()-t0:.0f}s)', flush=True)
pickle.dump(res, open('complex_variants.pkl', 'wb'))
