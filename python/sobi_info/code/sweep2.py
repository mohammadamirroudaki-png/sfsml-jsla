import numpy as np, pickle, time
from core import *
A1 = ALPHA_DEFAULT[0]; A2 = ALPHA_DEFAULT[1]
def corr(m):
    y1, y2 = m.Y[:, 0], m.Y[:, 1]
    return abs(np.vdot(y1, y2))/np.linalg.norm(y1)/np.linalg.norm(y2)
def simple_bound(m):
    G = m.Y.conj().T@m.Y; C = (1+m.rho**2)/(1-m.rho**2)
    return (C.max()-1)*m.sigma2**2/np.linalg.eigvalsh(G).min()**2
def evaluate(m, L3=True):
    t0 = time.time()
    JX = J_full(m); cX = theta_crb_diag(JX, 8)
    s1 = sobi_info(m, 1)
    co1 = theta_crb_diag(s1['Jo'], 8, drop=m.idx_rho)
    csep = sep_crb_diag(m, s1['GD'], s1['Sw'])
    out = dict(corr=corr(m), amuse=(co1/cX-1).max(), amuse_all=co1/cX-1, sep=(csep/cX-1).max(), sep_all=csep/cX-1,
               eps=eps_SN(m), epsb=eps_SN_bound(m), simple=simple_bound(m), cX=cX)
    if L3:
        s3 = sobi_info(m, 3); co3 = theta_crb_diag(s3['Jo'], 8, drop=m.idx_rho)
        out['sobi3'] = (co3/cX-1).max()
    out['time'] = time.time()-t0
    return out
res = {}
f = lambda o: ' '.join(f'{k}={o[k]:.2e}' for k in ('corr', 'amuse', 'eps', 'epsb', 'simple', 'sep', 'sobi3') if k in o)
print('--- correlation sweep (Delta=6, SNR=10): alpha2 = alpha1 + eta (alpha2def - alpha1)', flush=True)
res['eta'] = []
for eta in (1, .5, .25, .1, .05, .02, .01):
    m = Model(centers=(-3, 3), snr_db=10, alpha=np.array([A1, A1+eta*(A2-A1)]))
    o = evaluate(m); o['eta'] = eta; res['eta'].append(o); print(f'eta={eta}:', f(o), flush=True)
print('--- Delta sweep (SNR=10)', flush=True)
res['Delta'] = []
for D in (40, 20, 12, 8, 6, 4, 3, 2):
    m = Model(centers=(-D/2, D/2), snr_db=10)
    o = evaluate(m); o['Delta'] = D; res['Delta'].append(o); print(f'Delta={D}:', f(o), flush=True)
print('--- spectral similarity rho2 (rho1=0.7, Delta=6, SNR=10)', flush=True)
res['rho2'] = []
for r2 in (-0.3, 0.0, 0.3, 0.5, 0.6, 0.65, 0.68):
    m = Model(centers=(-3, 3), snr_db=10, rhos=(0.7, r2))
    o = evaluate(m); o['rho2'] = r2; res['rho2'].append(o); print(f'rho2={r2}:', f(o), flush=True)
print('--- number of lags L (uniform JD) vs optimal in-subspace processing (Delta=6)', flush=True)
res['L'] = []
for snr in (0, 10, 20):
    m = Model(centers=(-3, 3), snr_db=snr)
    JX = J_full(m); cX = theta_crb_diag(JX, 8)
    for L in (1, 2, 3, 4, 5):
        s = sobi_info(m, L)
        co = theta_crb_diag(s['Jo'], 8, drop=m.idx_rho)
        W = list(range(-L, L+1))
        dSN = J_SN_closed(m, Xi_window(m, W))-J_SN_closed(m, Xi_window(m, [0]))
        copt = theta_crb_diag(s['Jr']-dSN, 8)   # best estimator that keeps only lag-0 noise-subspace stats (optimal AJD weighting)
        cr = theta_crb_diag(s['Jr'], 8)
        o = dict(snr=snr, L=L, sobi=(co/cX-1).max(), opt=(copt/cX-1).max(), r=(cr/cX-1).max())
        res['L'].append(o); print(o, flush=True)
pickle.dump(res, open('sweep2.pkl', 'wb'))
print('done')
