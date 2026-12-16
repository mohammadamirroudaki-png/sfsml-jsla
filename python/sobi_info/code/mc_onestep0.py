import numpy as np
from mc_onestep import *
m = Model(centers=(-3, 3), snr_db=0); T = 1000
s1 = sobi_info(m, 1); fit = Fitter(m, s1['Sw'])
cX = theta_crb_diag(J_full(m), 8)/T
rng = np.random.default_rng(99); E = {1: [], 2: [], 5: [], 10: []}; E0 = []
for i in range(300):
    x = gen_data(m, T, rng); Yh, s2 = sobi(*sample_covs(x, 1)); w = omega_vec(Yh, s2)
    th = np.concatenate([fit.group_nls(Yh, k, True) for k in range(m.K)]); E0.append(th-m.ang.ravel())
    p = init_from_groups(fit, Yh, s2, th)
    for it in range(1, 11):
        p = gn_step(fit, w, p)
        if it in E: E[it].append(p[:8]-m.ang.ravel())
f = lambda A: np.mean(10*np.log10((np.array(A)**2).mean(0)/cX))
g = lambda A: np.mean(10*np.log10(np.median(np.array(A)**2, 0)/0.4549/cX))
print('SNR=0 dB: mean dB  init %.2f | steps 1,2,5,10: %s' % (f(E0), [round(f(E[k]), 2) for k in E]))
print('          robust (median-based) dB  init %.2f | steps: %s' % (g(E0), [round(g(E[k]), 2) for k in E]))
