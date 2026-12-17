import numpy as np
from numpy.linalg import inv, qr
from core import Scen, a, ad
from final import Fixed, group_idx, phi
# (1) closed-form cross blocks of B_s:  [B_s]_{kj} = 2 Re( w_{k,j} w_{j,k}^T )
for kw in [{}, dict(rho=(0.7*np.exp(0.6j), 0.6*np.exp(-0.9j))), dict(centers=(-6., 0., 6.), rho=(0.7, -0.3, 0.2))]:
    sc = Scen(snr=10, **kw); F = Fixed(sc); Yp = np.linalg.pinv(sc.Y); err = 0
    for k in range(sc.K):
        ik, _ = group_idx(sc, k); Wk = np.array([Yp@sc.par[i][2] for i in ik]).T
        for j in range(sc.K):
            if j == k: continue
            ij, _ = group_idx(sc, j); Wj = np.array([Yp@sc.par[i][2] for i in ij]).T
            Bkj = 2*np.real(np.outer(Wk[j], Wj[k])); err = max(err, np.max(np.abs(Bkj-F.Bs[np.ix_(ik, ij)]))/np.max(np.abs(F.Bs)))
    print(f"[B_s cross blocks closed form] K={sc.K}: rel err {err:.2e}")
# (2) predicted cross-correlation of the two groups' angle errors (Theorem 1, joint part)
def joint(sc):
    G = sc.Y.conj().T@sc.Y; Gam = np.eye(sc.K)+sc.sig2*inv(G); Pp, Dd, H = [], [], []
    for k in range(sc.K):
        D = np.stack([np.sqrt(sc.P[k])*sc.al[k][i]*ad(t) for i, t in enumerate(sc.th[k])], 1)
        Q, _ = qr(np.concatenate([sc.A[k], np.delete(sc.Y, k, 1)], 1)); P = np.eye(16)-Q@Q.conj().T
        Pp.append(P); Dd.append(D); H.append(np.real(D.conj().T@P@D))
    C = [[sc.sig2/2*inv(H[k])@np.real(Gam[j, k]*Dd[k].conj().T@Pp[k]@Pp[j]@Dd[j])@inv(H[j]) for j in range(sc.K)] for k in range(sc.K)]
    return np.block(C)
for kw in [dict(snr=0, Delta=3), dict(snr=-5, Delta=2), dict(snr=0)]:
    sc = Scen(**kw); C = joint(sc); d = np.sqrt(np.diag(C)); R = C/np.outer(d, d)
    print(kw, " max |corr| between groups:", np.round(np.max(np.abs(R[:4, 4:])), 3))
