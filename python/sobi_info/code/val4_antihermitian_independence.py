import numpy as np
from core import *
np.set_printoptions(precision=4, suppress=True, linewidth=160)
m = Model(centers=(-3, 3), snr_db=-5, rho_unknown=True)
U, Us, Un = eig_basis(m)
K, N = m.K, m.N
# complex statistics of SS block of lag1 in rotated basis: z = vec(Us^H Rhat(1) Us)  and lag0 SS
Rfun = lambda t: U.conj().T@(m.R(abs(t)))@U
C, P = bartlett(Rfun, N, 1)
def idx(u, i, j): return u*N*N+i*N+j
# Hermitian part H=(A+A^H)/2 and anti part S=(A-A^H)/2 for lag-1 SS block
pairs = [(i, j) for i in range(K) for j in range(K)]
def lin_comb(coefs):  # list of (index, coef, conj?) -> represent as augmented
    return coefs
# Build augmented covariance of zaug=[z; conj z] for SS lag0 and lag1 entries
ids = [idx(0, i, j) for i, j in pairs]+[idx(1, i, j) for i, j in pairs]
Cs = C[np.ix_(ids, ids)]; Ps = P[np.ix_(ids, ids)]
Aug = np.block([[Cs, Ps], [Ps.conj(), Cs.conj()]])
n = len(ids)
# vectors selecting Herm/anti parts of lag-1 block entries (as linear functionals on zaug)
def functional(i, j, kind):
    v = np.zeros(2*n, complex)
    a = ids.index(idx(1, i, j)); b = ids.index(idx(1, j, i))
    v[a] += 0.5; v[n+b] += 0.5*(1 if kind == 'H' else -1)  # (A_ij +/- conj(A_ji))/2
    return v
def f0(i, j):
    v = np.zeros(2*n, complex); v[ids.index(idx(0, i, j))] = 1; return v
H = [functional(i, j, 'H') for i, j in pairs]; S = [functional(i, j, 'S') for i, j in pairs]; Z0 = [f0(i, j) for i, j in pairs]
def cc(a, b):  # E[(a^T zaug)(b^T zaug)^*]
    return a@Aug@b.conj()
def pc(a, b):  # pseudo: E[(a zaug)(b zaug)]  = a Aug_pseudo b ; Aug pseudo = [[P,C],[C*,P*]]
    Augp = np.block([[Ps, Cs], [Cs.conj(), Ps.conj()]])
    return a@Augp@b
mx = 0
for s in S:
    for h in H+Z0:
        mx = max(mx, abs(cc(s, h)), abs(pc(s, h)))
print('max |cov| between anti-Hermitian lag-1 SS entries and (Herm lag-1, lag-0 SS) entries:', mx, ' scale', abs(Cs).max())
