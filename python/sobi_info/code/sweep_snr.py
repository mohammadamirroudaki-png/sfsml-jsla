import numpy as np, pickle, time
from core import *
np.set_printoptions(precision=4, suppress=True, linewidth=160)
snrs = [-5, 0, 5, 10, 15, 20, 25, 30, 35, 40]
res = []
for snr in snrs:
    t0 = time.time()
    r = dict(snr=snr)
    mu = Model(centers=(-3, 3), snr_db=snr, rho_unknown=True)
    mk = Model(centers=(-3, 3), snr_db=snr, rho_unknown=False)
    JX = J_full(mu); cX = theta_crb_diag(JX, 8)
    JXk = J_full(mk); cXk = theta_crb_diag(JXk, 8)
    s1 = sobi_info(mu, 1)
    cr1 = theta_crb_diag(s1['Jr'], 8)
    co1 = theta_crb_diag(s1['Jo'], 8, drop=mu.idx_rho)
    dSN = J_SN_closed(mu, Xi_window(mu, [-1, 0, 1]))-J_SN_closed(mu, Xi_window(mu, [0]))
    cpred = theta_crb_diag(s1['Jr']-dSN, 8)
    csep1 = sep_crb_diag(mu, s1['GD'], s1['Sw'])
    s1k = sobi_info(mk, 1)
    co1k = theta_crb_diag(s1k['Jo'], 8)
    s3 = sobi_info(mu, 3)
    co3 = theta_crb_diag(s3['Jo'], 8, drop=mu.idx_rho)
    cr3 = theta_crb_diag(s3['Jr'], 8)
    r.update(cX=cX, cXk=cXk, cr1=cr1, co1=co1, cpred=cpred, csep1=csep1, co1k=co1k, co3=co3, cr3=cr3,
             epsSN=eps_SN(mu), epsSNb=eps_SN_bound(mu))
    res.append(r)
    f = lambda a, b: (a/b-1).max()
    print(f'SNR={snr:3d}: rel CRB increase (max over 8 angles) | r(1)/X {f(cr1, cX):.2e} | AMUSE/X {f(co1, cX):.2e} (pred {f(cpred, cX):.2e}) | AMUSE rho-known {f(co1k, cXk):.2e} | SOBI L=3 {f(co3, cX):.2e} | sep(L=1) {f(csep1, cX):.2e} | eps_SN {r["epsSN"]:.2e} bound {r["epsSNb"]:.2e} ({time.time()-t0:.0f}s)', flush=True)
pickle.dump(res, open('sweep_snr.pkl', 'wb'))
