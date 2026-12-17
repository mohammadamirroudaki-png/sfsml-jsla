# final.py -- closed-form leakage information, certificates, thresholds (Theorems 2-3, Corollary 1)
import numpy as np
from numpy.linalg import inv
from scipy.linalg import eigh as geigh
from core import Scen
db = lambda x: 10*np.log10(x)
def group_idx(sc, k):
    idx = [i for i, p in enumerate(sc.par[:sc.nu]) if p[1] == k]
    return idx, [j for j, i in enumerate(idx) if sc.par[i][0] == 'th']
def phi(ra, rb): return (1+abs(ra)**2-2*np.real(np.conj(ra)*rb))/(1-abs(ra)**2)       # int f_b/f_a
def leak_L(sc, k):
    idx, _ = group_idx(sc, k); W = np.array([np.linalg.pinv(sc.Y)@sc.par[i][2] for i in idx]).T
    L = np.zeros((len(idx),)*2)
    for a_ in range(sc.K):
        if a_ != k: L += 2*phi(sc.rho[a_], sc.rho[k])*np.real(np.outer(W[a_].conj(), W[a_]))
    return L
class Fixed:                       # epsilon-independent quantities: Abar, B_s, G, C_f  (computed once)
    def __init__(s, sc):
        s.sc = sc; Us, s.Un = sc.subspaces(); s.Ab = sc.Abar(s.Un); s.G = sc.Y.conj().T@sc.Y
        s.Gi = inv(s.G); s.kap, _, _, s.Bs = sc.kappa(); s.D = sc.Delta(s.Un)
        s.Cf = np.diag([(1+abs(r)**2)/(1-abs(r)**2) for r in sc.rho])
        s.g = np.concatenate([[s.Gi[k, k].real]*len(sc.th[k]) for k in range(sc.K)])
        s.ai = np.diag(inv(s.Ab))[sc.ith]; s.lamB = geigh(s.Bs, s.Ab, eigvals_only=True).max()
        s.errL, kl = 0.0, []
        for k in range(sc.K):
            idx, th = group_idx(sc, k); L = leak_L(sc, k); Bk = s.Bs[np.ix_(idx, idx)]
            s.errL = max(s.errL, np.max(np.abs(L-Bk))/np.max(np.abs(Bk)))
            Ai = inv(s.Ab[np.ix_(idx, idx)]); kl += [(Ai@L@Ai)[j, j]/Ai[j, j] for j in th]
        s.kapL = np.array(kl)
    def JSN(s, Xi, eps):
        return np.array([[2/eps*np.real(np.trace(Xi@q.conj().T@p)) for q in s.D] for p in s.D])
    def c1(s, eps): return (1+eps*s.g)*s.ai/np.diag(inv(s.Ab+eps*s.Bs))[s.sc.ith]
    def c0(s, eps): return (1+eps*s.g)*(1+eps*s.lamB)
    def c3(s, eps):
        Xb = np.eye(s.sc.K)-eps*inv(s.G+eps*s.Cf); cp = (1+eps*s.g)*eps*s.ai
        return cp/np.diag(inv(s.JSN(Xb, eps)+s.Bs))[s.sc.ith]
def exact(sc, F=None):
    F = Fixed(sc) if F is None else F; eps = sc.sig2
    crb = np.diag(inv(sc.J_rot()))[sc.ith]; cp = np.concatenate([np.diag(c) for c in sc.C_pdml()])
    c2 = cp/np.diag(inv(F.JSN(sc.Xi_inf(), eps)+F.Bs))[sc.ith]
    return dict(act=cp/crb, c2=c2, c3=F.c3(eps), c1=F.c1(eps), c0=F.c0(eps), cp=cp, crb=crb)
