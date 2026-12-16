"""Validation of the delta-method covariance of the SOBI output (3000 trials)."""
import numpy as np, time
from estimators import *
m = Model(centers=(-3, 3), snr_db=10); T = 1000; trials = 3000
s1 = sobi_info(m, 1); w0 = omega_true(m)
rng = np.random.default_rng(2024); W = []
t0 = time.time()
for i in range(trials):
    x = gen_data(m, T, rng); R0, Rs = sample_covs(x, 1); W.append(omega_vec(*sobi(R0, Rs)))
W = np.array(W); emp = T*np.cov((W-w0).T); th = s1['Sw']
r = np.diag(emp)/np.diag(th)
print(f'{trials} trials, T={T}, SNR=10 dB ({time.time()-t0:.0f}s)')
print(f'var ratio emp/theory over 63 coords: median {np.median(r):.3f} mean {r.mean():.3f} min {r.min():.3f} max {r.max():.3f} (sampling sd {np.sqrt(2/trials):.3f}); trace ratio {np.trace(emp)/np.trace(th):.3f}')
print('normalised bias |mean err|*sqrt(T)/std, max over coords: %.3f' % (np.abs((W-w0).mean(0))*np.sqrt(T)/np.sqrt(np.diag(th))).max())
GD = s1['GD']
Je = info(GD, emp); Jt = s1['Jo']
ce = np.sqrt(theta_crb_diag(Je, 8, drop=m.idx_rho))/rad; ct = np.sqrt(theta_crb_diag(Jt, 8, drop=m.idx_rho))/rad
np.set_printoptions(precision=3, suppress=True)
print('CRB_SOBI std (deg*sqrtT) from empirical cov:', ce); print('CRB_SOBI std (deg*sqrtT) from theory       :', ct)
