
import numpy as np
from itertools import combinations, permutations
from scipy.linalg import eigh as geigh
from scipy.signal import lfilter
from scipy.optimize import linear_sum_assignment
d2r = np.pi/180

# ---------------- array and scenarios (a(theta)_n = exp(j pi n sin theta), n = 0..N-1)
def steer(N, th):
    n = np.arange(N)[:, None]
    return np.exp(1j*np.pi*n*np.sin(np.atleast_1d(th))[None, :])

def dsteer(N, th):
    th = np.atleast_1d(th); n = np.arange(N)[:, None]
    return 1j*np.pi*n*np.cos(th)[None, :]*np.exp(1j*np.pi*n*np.sin(th)[None, :])

def normalize(groups, N):
    return [(th, al*np.sqrt(N)/np.linalg.norm(steer(N, th)@al)) for th, al in groups]

def nominal(N=16):
    a1 = np.array([1, 0.9*np.exp(1j), 0.6*np.exp(-0.8j), 0.5*np.exp(2.2j)])
    a2 = np.array([1, 0.85*np.exp(-1.3j), 0.55*np.exp(0.5j), 0.45*np.exp(-2j)])
    offs = np.array([-2., 2., -12., 14.])
    return normalize([((-3+offs)*d2r, a1), ((3+offs)*d2r, a2)], N)

def random_geometry(rng, K=2, min_near=1.0, near_half=3.0, far_lo=10, far_hi=20):
    Dl = rng.uniform(4, 12); cen = (np.arange(K)-(K-1)/2)*Dl
    while True:
        groups = []
        for k in range(K):
            c = np.sort(rng.uniform(-near_half, near_half, 2))
            if c[1]-c[0] < min_near:
                break
            far = rng.uniform(far_lo, far_hi, 2)*rng.choice([-1, 1], 2)
            th = (cen[k]+np.r_[c, far])*d2r
            al = np.r_[1, rng.uniform(0.4, 1, 3)]*np.exp(1j*np.r_[0, rng.uniform(0, 2*np.pi, 3)])
            groups.append((th, al))
        if len(groups) == K:
            allth = np.concatenate([g[0] for g in groups])
            if np.min(np.diff(np.sort(allth))) > 0.3*d2r:
                return groups

# ---------------- structured model: eta = [theta | per group Re a_k1, (Re,Im) a_k2..a_kM | s2], v_k = A(theta_k) a_k
class Model:
    def __init__(self, N, Ms):
        self.N = N; self.Ms = list(Ms); self.K = len(Ms); self.D = sum(Ms)
        self.ith = []; o = 0
        for M in Ms: self.ith.append(np.arange(o, o+M)); o += M
        self.ial = []
        for M in Ms: self.ial.append(np.arange(o, o+2*M-1)); o += 2*M-1
        self.is2 = o; self.p = o+1
    def pack(self, ths, als, s2):
        eta = np.zeros(self.p)
        for k in range(self.K):
            a = als[k]*np.exp(-1j*np.angle(als[k][0]))
            eta[self.ith[k]] = ths[k]
            eta[self.ial[k]] = np.r_[a[0].real, np.ravel(np.column_stack([a[1:].real, a[1:].imag]))]
        eta[self.is2] = s2
        return eta
    def unpack(self, eta):
        ths, als = [], []
        for k in range(self.K):
            ths.append(eta[self.ith[k]].copy()); r = eta[self.ial[k]]
            als.append(np.r_[r[0], r[1::2]+1j*r[2::2]])
        return ths, als, eta[self.is2]
    def V(self, eta):
        ths, als, _ = self.unpack(eta)
        return np.column_stack([steer(self.N, t)@a for t, a in zip(ths, als)])
    def dV(self, eta):
        ths, als, _ = self.unpack(eta)
        ks = np.zeros(self.p-1, int); dv = np.zeros((self.p-1, self.N), complex)
        for k in range(self.K):
            A = steer(self.N, ths[k]); dA = dsteer(self.N, ths[k])
            for i, ip in enumerate(self.ith[k]):
                ks[ip] = k; dv[ip] = als[k][i]*dA[:, i]
            idx = self.ial[k]; ks[idx] = k; dv[idx[0]] = A[:, 0]
            for i in range(1, self.Ms[k]):
                dv[idx[2*i-1]] = A[:, i]; dv[idx[2*i]] = 1j*A[:, i]
        return ks, dv
    def R(self, eta):
        V = self.V(eta); return V@V.conj().T+eta[self.is2]*np.eye(self.N)
    def dR(self, eta):
        V = self.V(eta); ks, dv = self.dV(eta)
        M = dv[:, :, None]*V[:, ks].T.conj()[:, None, :]
        out = np.empty((self.p, self.N, self.N), complex)
        out[:-1] = M+np.conj(np.transpose(M, (0, 2, 1))); out[-1] = np.eye(self.N)
        return out
    def loglik(self, eta, Rh):
        if eta[self.is2] <= 0: return -np.inf
        R = self.R(eta)
        try: L = np.linalg.cholesky(R)
        except np.linalg.LinAlgError: return -np.inf
        d = np.real(np.diag(L))
        if d.min() <= 0 or d.max()/d.min() > 1e6: return -np.inf
        Z = np.linalg.solve(L, Rh); W = np.linalg.solve(L, Z.conj().T)
        return -2*np.sum(np.log(d))-np.real(np.trace(W))
    def score_fisher(self, eta, Rh):
        R = self.R(eta); Ri = np.linalg.inv(R); dR = self.dR(eta)
        E = Ri@(Rh-R)@Ri
        s = np.real(np.einsum('pij,ji->p', dR, E))
        X = np.einsum('ij,pjk->pik', Ri, dR)
        F = np.real(np.einsum('pij,qji->pq', X, X))
        return s, F

def scoring(m, eta, Rh, maxit=30, tol=1e-10):
    """Fisher scoring on the iid-SML likelihood; halve the step until l_T does not decrease. Returns eta, its, lambda of step 1."""
    eta = eta.copy(); L = m.loglik(eta, Rh); lam1 = None
    for it in range(1, maxit+1):
        s, F = m.score_fisher(eta, Rh)
        try: step = np.linalg.solve(F, s)
        except np.linalg.LinAlgError: return eta, it, lam1
        t = 1.0; ok = False
        while t > 1e-4:
            c = eta+t*step; Lc = m.loglik(c, Rh)
            if np.isfinite(Lc) and Lc >= L-1e-12*abs(L): ok = True; break
            t /= 2
        if lam1 is None: lam1 = t if ok else 0.0
        if not ok: return eta, it, lam1
        eta = c; L = Lc
        if np.max(np.abs(t*step[:m.D])) < tol: return eta, it, lam1
    return eta, maxit, lam1

# ---------------- theory
def sandwich_generic(dR, R, V, rhos):
    Ri = np.linalg.inv(R)
    X = np.einsum('ij,pjk->pik', Ri, dR)
    F = np.real(np.einsum('pij,qji->pq', X, X))
    B = np.einsum('pij,jk->pik', X, Ri)
    Om = F.copy(); K = V.shape[1]
    for k in range(K):
        for l in range(K):
            r = rhos[k]*rhos[l]
            if r == 0: continue
            c = 2*r/(1-r)
            a = np.einsum('i,pij,j->p', V[:, l].conj(), B, V[:, k])
            b = np.einsum('i,pij,j->p', V[:, k].conj(), B, V[:, l])
            Om += c*np.real(np.outer(a, b))
    Fi = np.linalg.inv(F)
    return Fi@Om@Fi, Fi, F

def theory_struct(m, eta, rhos):
    S, Fi, F = sandwich_generic(m.dR(eta), m.R(eta), m.V(eta), rhos)
    return S[:m.D, :m.D], Fi[:m.D, :m.D]

def theory_unstruct(N, groups, s2, rhos):
    """unstructured model R = A P A^H + s2 I, P Hermitian (D^2 real parameters), at P = blkdiag(a_k a_k^H)."""
    th = np.concatenate([g[0] for g in groups]); A = steer(N, th); dA = dsteer(N, th); D = th.size
    P = np.zeros((D, D), complex); o = 0
    for t, a in groups:
        M = t.size; P[o:o+M, o:o+M] = np.outer(a, a.conj()); o += M
    PAH = P@A.conj().T; mats = []
    for i in range(D):
        M = np.outer(dA[:, i], PAH[i]); mats.append(M+M.conj().T)
    for i in range(D):
        mats.append(np.outer(A[:, i], A[:, i].conj()))
    for i in range(D):
        for j in range(i+1, D):
            M = np.outer(A[:, i], A[:, j].conj()); mats.append(M+M.conj().T); mats.append(1j*M-1j*M.conj().T)
    mats.append(np.eye(N, dtype=complex))
    R = A@P@A.conj().T+s2*np.eye(N)
    V = np.column_stack([steer(N, t)@a for t, a in groups])
    S, Fi, F = sandwich_generic(np.array(mats), R, V, rhos)
    return S[:D, :D], Fi[:D, :D], np.linalg.cond(F)

def crb_X(m, eta, rhos, nw=2048):
    rhos = np.asarray(rhos, float); V = m.V(eta); N = m.N; K = m.K; s2 = eta[m.is2]
    ks, dv = m.dV(eta)
    M = dv[:, :, None]*V[:, ks].T.conj()[:, None, :]; dR0 = M+np.conj(np.transpose(M, (0, 2, 1)))
    VV = np.einsum('ik,jk->kij', V, V.conj()); P = m.p+K; J = np.zeros((P, P))
    for om in 2*np.pi*(np.arange(nw)+0.5)/nw-np.pi:
        den = 1-2*rhos*np.cos(om)+rhos**2; f = (1-rhos**2)/den
        df = (-2*rhos*den-(1-rhos**2)*(2*rhos-2*np.cos(om)))/den**2
        S = np.einsum('k,kij->ij', f, VV)+s2*np.eye(N); Si = np.linalg.inv(S)
        dS = np.concatenate([f[ks][:, None, None]*dR0, np.eye(N)[None], df[:, None, None]*VV])
        X = np.einsum('ij,pjk->pik', Si, dS); J += np.real(np.einsum('pij,qji->pq', X, X))
    return np.linalg.inv(J/nw)[:m.D, :m.D]

# ---------------- data
def gen_data(rng, Y, rhos, s2, T, kind='gauss'):
    N, K = Y.shape; rhos = np.asarray(rhos, float); S = np.empty((K, T), complex)
    for k in range(K):
        c = np.sqrt(1-rhos[k]**2)
        if kind == 'gauss':
            w = (rng.standard_normal(T)+1j*rng.standard_normal(T))/np.sqrt(2)
            s0 = (rng.standard_normal()+1j*rng.standard_normal())/np.sqrt(2)
        else:   # AR(1)-filtered QPSK innovations, 200-sample burn-in
            w = np.exp(1j*(np.pi/4+np.pi/2*rng.integers(0, 4, T)))
            wb = np.exp(1j*(np.pi/4+np.pi/2*rng.integers(0, 4, 200)))
            s0 = lfilter([c], [1, -rhos[k]], wb)[-1]
        S[k] = lfilter([c], [1, -rhos[k]], w, zi=[rhos[k]*s0])[0]
    Nn = np.sqrt(s2/2)*(rng.standard_normal((N, T))+1j*rng.standard_normal((N, T)))
    return Y@S+Nn

# ---------------- estimators
def amuse(X, K):
    N, T = X.shape; R0 = X@X.conj().T/T; R1 = X[:, 1:]@X[:, :-1].conj().T/(T-1)
    w, U = np.linalg.eigh(R0); w = w[::-1]; U = U[:, ::-1]
    s2 = w[K:].mean(); Us = U[:, :K]; L = np.sqrt(np.maximum(w[:K]-s2, 1e-12))
    W = (Us/L).conj().T; C = W@R1@W.conj().T; _, Vv = np.linalg.eigh((C+C.conj().T)/2)
    return Us@np.diag(L)@Vv, s2, R0

def mp(y, M, L=None):
    """forward-backward matrix pencil on one vector (ULA); returns M angles (rad, sorted)."""
    N = y.size; L = N//2 if L is None else L
    yb = np.conj(y[::-1])
    H = np.vstack([np.array([y[i:i+L+1] for i in range(N-L)]), np.array([yb[i:i+L+1] for i in range(N-L)])])
    _, _, Vh = np.linalg.svd(H); W = Vh[:M].T
    z = np.linalg.eigvals(np.linalg.pinv(W[:-1])@W[1:])
    return np.sort(np.arcsin(np.clip(np.angle(z)/np.pi, -1, 1)))

def pdml_gn(y, Yo, th, steps=3):
    """Gauss-Newton (Kaufman Jacobian) on ||P^perp_[A(th), Yo] y||^2, halving the step if the residual grows."""
    N = y.size; th = np.array(th, float); M = th.size
    def res(t):
        B = np.hstack([steer(N, t), Yo]); beta = np.linalg.lstsq(B, y, rcond=None)[0]; r = y-B@beta
        return np.real(np.vdot(r, r)), beta, B
    f, beta, B = res(th)
    for _ in range(steps):
        Qb, _ = np.linalg.qr(B); Pp = np.eye(N)-Qb@Qb.conj().T
        G = Pp@dsteer(N, th)*beta[:M][None, :]
        step = np.linalg.solve(np.real(G.conj().T@G), np.real(G.conj().T@(Pp@y)))
        t = 1.0
        while t > 1e-3:
            fn, bn, Bn = res(th+t*step)
            if fn <= f: break
            t /= 2
        else:
            break
        th = th+t*step; f, beta, B = fn, bn, Bn
    return th

def alg1_start(m, Yh, s2h, nGN=3):
    N = m.N; tt, aa = [], []
    for k in range(m.K):
        y = Yh[:, k]; Yo = np.delete(Yh, k, axis=1); t = mp(y, m.Ms[k])
        if nGN > 0: t = pdml_gn(y, Yo, t, nGN)
        t = np.arcsin(np.sin(t))
        a = np.linalg.lstsq(np.hstack([steer(N, t), Yo]), y, rcond=None)[0][:m.Ms[k]]
        o = np.argsort(-np.abs(a)); tt.append(t[o]); aa.append(a[o])
    return m.pack(tt, aa, s2h)

def conj_sym_basis(D):
    cols = []
    for mm in range(D+1):
        if mm < D-mm:
            e = np.zeros(D+1, complex); e[mm] = 1; e[D-mm] = 1; cols.append(e)
            e = np.zeros(D+1, complex); e[mm] = 1j; e[D-mm] = -1j; cols.append(e)
        elif mm == D-mm:
            e = np.zeros(D+1, complex); e[mm] = 1; cols.append(e)
    return np.column_stack(cols)

def mode_doa(Rh, D, dp, n_iter=2):
    """MODE / root-WSF for a ULA (conjugate-symmetric polynomial, signal-subspace dimension dp). Returns D angles."""
    N = Rh.shape[0]; w, U = np.linalg.eigh(Rh); w = w[::-1]; U = U[:, ::-1]
    s2 = w[dp:].mean(); Es = U[:, :dp]; ls = w[:dp]; Wt = (ls-s2)**2/ls
    Q = conj_sym_basis(D); BQ = np.real(Q.conj().T@Q)
    Hs = [np.array([Es[n:n+D+1, i] for n in range(N-D)]) for i in range(dp)]
    G = np.eye(N-D)
    for it in range(n_iter):
        Mx = sum(Wt[i]*Hs[i].conj().T@G@Hs[i] for i in range(dp))
        _, ev = geigh(np.real(Q.conj().T@Mx@Q), BQ); b = Q@ev[:, 0]
        Bh = np.zeros((N-D, N), complex)
        for n in range(N-D): Bh[n, n:n+D+1] = b
        G = np.linalg.inv(Bh@Bh.conj().T)
    z = np.roots(b[::-1])
    return np.sort(np.arcsin(np.clip(np.angle(z)/np.pi, -1, 1))), s2, Es, ls

def mode_start(m, th_all, Es, ls, s2):
    """association of the D angles to K=2 sources by rank reduction of P^perp_A(group) Es, then gains and powers."""
    N = m.N; D = th_all.size; idx = np.arange(D); best = None
    for G0 in combinations(range(1, D), m.Ms[0]-1):
        g0 = np.r_[0, G0]; g1 = np.setdiff1d(idx, g0); cost = 0.0; cs = []
        for g in (g0, g1):
            Qa, _ = np.linalg.qr(steer(N, th_all[g])); Pp = Es-Qa@(Qa.conj().T@Es)
            _, sv, vh = np.linalg.svd(Pp); cost += sv[-1]**2; cs.append(vh[-1].conj())
        if best is None or cost < best[0]: best = (cost, (g0, g1), cs)
    _, gs, cs = best
    Lm = np.diag(np.maximum(ls-s2, 1e-12)).astype(complex)
    Mx = np.column_stack([np.ravel(np.outer(c, c.conj())) for c in cs])
    p = np.linalg.lstsq(np.vstack([Mx.real, Mx.imag]), np.r_[np.ravel(Lm).real, np.ravel(Lm).imag], rcond=None)[0]
    p = np.maximum(p, 1e-6); tt, aa = [], []
    for k, g in enumerate(gs):
        y = np.sqrt(p[k])*(Es@cs[k]); th = th_all[g]
        a = np.linalg.lstsq(steer(N, th), y, rcond=None)[0]; o = np.argsort(-np.abs(a)); tt.append(th[o]); aa.append(a[o])
    return m.pack(tt, aa, s2)

# ---------------- evaluation helpers
def group_err(m, eta, ths_true):
    ths, _, _ = m.unpack(eta); best = None
    for perm in permutations(range(m.K)):
        if any(ths[perm[k]].size != ths_true[k].size for k in range(m.K)): continue
        e = np.concatenate([np.sort(np.arcsin(np.sin(ths[perm[k]])))-np.sort(ths_true[k]) for k in range(m.K)])
        c = np.sum(e**2)
        if best is None or c < best[0]: best = (c, e)
    return best[1]

def flat_err(th_est, ths_true):
    """Hungarian matching of an unlabelled angle set to the true angles; returned in the group-sorted order."""
    tt = np.concatenate([np.sort(t) for t in ths_true])
    ri, ci = linear_sum_assignment(np.abs(tt[:, None]-np.asarray(th_est)[None, :]))
    e = np.empty(tt.size); e[ri] = np.asarray(th_est)[ci]-tt[ri]; return e

def sorted_diag(m, C, ths_true):
    v = np.diag(C); return np.concatenate([v[m.ith[k]][np.argsort(ths_true[k])] for k in range(m.K)])
