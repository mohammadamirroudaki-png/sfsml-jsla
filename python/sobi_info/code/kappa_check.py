"""Leading high-SNR coefficient of the AMUSE CRB loss (Theorem 5d) vs exact values from the SNR sweep."""
import numpy as np, pickle
from core import *
res = pickle.load(open('sweep_snr.pkl', 'rb'))
print('SNR | per-angle relative CRB increase AMUSE/X (exact)  vs  leading term sigma^4*kappa_i  | simple bound max(c-1)(s2/lmin G)^2')
for r in res:
    if r['snr'] > 35: continue
    m = Model(centers=(-3, 3), snr_db=r['snr'])
    U, Us, Un = eig_basis(m)
    Dl = np.einsum('na,pnk->pak', Un.conj(), m.dY)
    sel = list(range(m.nth))+[p for k in range(m.K) for p in m.group_cols(k)[m.M:-1]]   # theta and alpha (P, sigma2, rho excluded)
    G = m.Y.conj().T@m.Y; C = np.diag((1+m.rho**2)/(1-m.rho**2))
    Gi = np.linalg.inv(G); Bm = Gi@(C-np.eye(m.K))@Gi
    A = 2*np.einsum('qak,pak->pq', Dl[sel].conj(), Dl[sel]).real
    B = 2*np.einsum('kl,qal,pak->pq', Bm, Dl[sel].conj(), Dl[sel]).real
    Ai = np.linalg.inv(A)
    kap = np.diag(Ai@B@Ai)[:m.nth]/np.diag(Ai)[:m.nth]
    lead = m.sigma2**2*kap
    exact = r['co1']/r['cX']-1
    simple = (C.diagonal().max()-1)*m.sigma2**2/np.linalg.eigvalsh(G).min()**2
    print(f"{r['snr']:3d} | exact max {exact.max():.3e}  lead max {lead.max():.3e}  ratio exact/lead per angle {np.round(exact/lead, 3)} | bound {simple:.2e}")
