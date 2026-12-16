"""Correlation of the two group signatures pushed towards 1 (Delta=2 deg), SNR 10 and 0 dB."""
import numpy as np, pickle, time
from core import *
A1 = ALPHA_DEFAULT[0]; A2 = ALPHA_DEFAULT[1]
def corr(m):
    y1, y2 = m.Y[:, 0], m.Y[:, 1]
    return abs(np.vdot(y1, y2))/np.linalg.norm(y1)/np.linalg.norm(y2)
def simple_bound(m):
    G = m.Y.conj().T@m.Y; C = (1+m.rho**2)/(1-m.rho**2)
    return (C.max()-1)*m.sigma2**2/np.linalg.eigvalsh(G).min()**2
res = []
for snr in (10, 0):
    for D, eta in [(2, 1), (2, .5), (2, .25), (2, .1), (2, .05), (2, .02), (2, .01), (1, .01), (0.5, .01), (0.5, .003)]:
        t0 = time.time()
        m = Model(centers=(-D/2, D/2), snr_db=snr, alpha=np.array([A1, A1+eta*(A2-A1)]))
        JX = J_full(m); cX = theta_crb_diag(JX, 8)
        s1 = sobi_info(m, 1)
        co = theta_crb_diag(s1['Jo'], 8, drop=m.idx_rho); cr = theta_crb_diag(s1['Jr'], 8)
        cs = sep_crb_diag(m, s1['GD'], s1['Sw'])
        o = dict(snr=snr, Delta=D, eta=eta, corr=corr(m), amuse=(co/cX-1).max(), r1=(cr/cX-1).max(), sep=(cs/cX-1).max(),
                 eps=eps_SN(m), epsb=eps_SN_bound(m), simple=simple_bound(m),
                 lmin=np.linalg.eigvalsh(m.Y.conj().T@m.Y).min()/m.sigma2, stdX=np.sqrt(cX)/rad)
        res.append(o)
        print(f"SNR={snr} Delta={D} eta={eta}: |gamma|={o['corr']:.4f} lmin(G)/s2={o['lmin']:.1f} | AMUSE/X={o['amuse']:.2e} r1/X={o['r1']:.2e} eps_SN={o['eps']:.2e} epsb={o['epsb']:.2e} simple={o['simple']:.2e} | sep/X={o['sep']:.2e} | stdX max={o['stdX'].max():.1f} ({time.time()-t0:.0f}s)", flush=True)
pickle.dump(res, open('sweep3.pkl', 'wb'))
print('done')
