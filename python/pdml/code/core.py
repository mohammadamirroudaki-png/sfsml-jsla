# core.py -- SOBI + per-group (projected) DML: closed-form theory, CRB_X, SML sandwich, simulation
import numpy as np
from numpy.linalg import eigh, inv, solve, qr
from scipy.signal import lfilter
N = 16
def a(t):  n = np.arange(N); return np.exp(1j*np.pi*n*np.sin(t))
def ad(t): n = np.arange(N); return 1j*np.pi*np.cos(t)*n*a(t)
def fspec(w, r): return (1-abs(r)**2)/np.abs(1-r*np.exp(-1j*w))**2

class Scen:
    def __init__(s, snr=10., Delta=6., offs=(-2, 2, -12, 14), rho=(0.7, -0.3), alphas=None,
                 centers=None, offs_list=None):
        centers = (-Delta/2, Delta/2) if centers is None else centers
        offs_list = [offs]*len(centers) if offs_list is None else offs_list
        if alphas is None:
            base = [np.array([1, .9*np.exp(1j), .6*np.exp(-.8j), .5*np.exp(2.2j)]),
                    np.array([1, .85*np.exp(-1.3j), .55*np.exp(.5j), .45*np.exp(-2j)]),
                    np.array([1, .8*np.exp(.4j), .5*np.exp(-1.5j), .4*np.exp(1.1j)])]
            alphas = [base[k % 3][:len(offs_list[k])] for k in range(len(centers))]
        s.th = [np.deg2rad(c+np.array(o, float)) for c, o in zip(centers, offs_list)]
        s.al = [np.asarray(x, complex) for x in alphas]; s.K = len(s.th)
        s.A = [np.stack([a(t) for t in th], 1) for th in s.th]
        s.P = [N/np.linalg.norm(A@al)**2 for A, al in zip(s.A, s.al)]   # ||y_k||^2 = N
        s.Y = np.stack([np.sqrt(P)*A@al for P, A, al in zip(s.P, s.A, s.al)], 1)
        s.rho = np.asarray(rho, complex); s.sig2 = 10**(-snr/10); s.snr = snr
        s.cplx = bool(np.any(np.abs(s.rho.imag) > 0)); s._build()
    def _build(s):
        s.par = []
        for k in range(s.K):
            sq, al, th = np.sqrt(s.P[k]), s.al[k], s.th[k]
            for i in range(len(th)): s.par.append(('th', k, sq*al[i]*ad(th[i])))
            for i in range(1, len(th)): s.par.append(('re', k, sq*a(th[i])))
            for i in range(1, len(th)): s.par.append(('im', k, 1j*sq*a(th[i])))
        s.nu = len(s.par)
        for k in range(s.K): s.par.append(('P', k, s.Y[:, k]/(2*s.P[k])))
        s.par.append(('s2', -1, None))
        for k in range(s.K):
            s.par.append(('rr', k, None))
            if s.cplx: s.par.append(('ri', k, None))
        s.ith = [i for i, p in enumerate(s.par) if p[0] == 'th']
    # ---------- Whittle information (optionally in rotated coordinates U) ----------
    def whittle(s, U=None, sig2=None, Mw=2048, idx=None, ch=128):
        U = np.eye(N) if U is None else U; sig2 = s.sig2 if sig2 is None else sig2
        idx = list(range(len(s.par))) if idx is None else idx
        Yu = U.conj().T@s.Y; n = U.shape[1]; J = np.zeros((len(idx),)*2); W = 2*np.pi*np.arange(Mw)/Mw
        for c0 in range(0, Mw, ch):
            w = W[c0:c0+ch]; F = len(w); f = np.stack([fspec(w, r) for r in s.rho], 1)
            S = np.einsum('fk,ik,jk->fij', f, Yu, Yu.conj()) + sig2*np.eye(n); Si = np.linalg.inv(S); X = []
            for j in idx:
                t, k, dy = s.par[j]
                if t in ('th', 're', 'im', 'P'):
                    d = U.conj().T@dy; yk = Yu[:, k]
                    dS = f[:, k, None, None]*(np.outer(d, yk.conj())+np.outer(yk, d.conj()))[None]
                elif t == 's2': dS = np.broadcast_to(np.eye(n), (F, n, n))
                else:
                    h = 1e-6; dr = h if t == 'rr' else 1j*h
                    df = (fspec(w, s.rho[k]+dr)-fspec(w, s.rho[k]-dr))/(2*h)
                    dS = df[:, None, None]*np.outer(Yu[:, k], Yu[:, k].conj())[None]
                X.append(Si@dS)
            X = np.array(X); P = len(idx)
            J += np.real(X.reshape(P, -1)@np.swapaxes(X, 2, 3).reshape(P, -1).T)
        return J/Mw
    def subspaces(s):
        w, V = eigh(s.Y@s.Y.conj().T); V = V[:, np.argsort(w)[::-1]]; return V[:, :s.K], V[:, s.K:]
    def Delta(s, Un):
        D = []
        for t, k, dy in s.par[:s.nu]:
            M = np.zeros((Un.shape[1], s.K), complex); M[:, k] = Un.conj().T@dy; D.append(M)
        return D
    def Abar(s, Un=None):
        Un = s.subspaces()[1] if Un is None else Un; D = s.Delta(Un)
        return np.array([[2*np.real(np.trace(q.conj().T@p)) for q in D] for p in D])
    def Xi_inf(s, Mw=4096):
        G = s.Y.conj().T@s.Y; w = 2*np.pi*np.arange(Mw)/Mw; f = np.stack([fspec(w, r) for r in s.rho], 1)
        return np.eye(s.K) - np.array([inv(np.diag(1/fi)+G/s.sig2) for fi in f]).mean(0)
    def J_rot(s, Mw=2048):          # exact Whittle FIM via rotated decomposition SS + SN(Xi_inf) + NN
        Us, Un = s.subspaces(); J = s.whittle(U=Us, Mw=Mw); D = s.Delta(Un); Xi = s.Xi_inf(Mw)
        for i, p in enumerate(D):
            for j, q in enumerate(D): J[i, j] += 2/s.sig2*np.real(np.trace(Xi@q.conj().T@p))
        i2 = [i for i, p in enumerate(s.par) if p[0] == 's2'][0]; J[i2, i2] += (N-s.K)/s.sig2**2
        return J
    # ---------- closed-form asymptotic covariance of SOBI + projected DML (per sample) ----------
    def C_pdml(s):
        Gi = inv(s.Y.conj().T@s.Y); out = []
        for k in range(s.K):
            Dd = np.stack([np.sqrt(s.P[k])*s.al[k][i]*ad(t) for i, t in enumerate(s.th[k])], 1)
            Q, _ = qr(np.concatenate([s.A[k], np.delete(s.Y, k, 1)], 1))
            H = np.real(Dd.conj().T@(Dd-Q@(Q.conj().T@Dd)))
            out.append(s.sig2/2*(1+s.sig2*Gi[k, k].real)*inv(H))
        return out
    # ---------- asymptotic covariance of full-data i.i.d.-Gaussian SML (sandwich, colored sources) ----------
    def C_sml(s, Mw=2048):
        idx = [i for i, p in enumerate(s.par) if p[0] in ('th', 're', 'im', 'P', 's2')]
        R = s.Y@s.Y.conj().T+s.sig2*np.eye(N); Ri = inv(R); dR = []
        for j in idx:
            t, k, dy = s.par[j]
            dR.append(np.eye(N) if t == 's2' else np.outer(dy, s.Y[:, k].conj())+np.outer(s.Y[:, k], dy.conj()))
        Mp = np.array([Ri@d@Ri for d in dR]); Aa = np.array([Ri@d for d in dR]); P = len(idx)
        Jiid = np.real(Aa.reshape(P, -1)@np.swapaxes(Aa, 1, 2).reshape(P, -1).T)
        V = np.zeros((P, P)); W = 2*np.pi*np.arange(Mw)/Mw
        for c0 in range(0, Mw, 64):
            w = W[c0:c0+64]; f = np.stack([fspec(w, r) for r in s.rho], 1)
            S = np.einsum('fk,ik,jk->fij', f, s.Y, s.Y.conj())+s.sig2*np.eye(N)
            X = np.einsum('pij,fjk->pfik', Mp, S)
            V += np.real(X.reshape(P, -1)@np.swapaxes(X, 2, 3).reshape(P, -1).T)
        Ji = inv(Jiid); C = Ji@(V/Mw)@Ji; pos = [idx.index(i) for i in s.ith]
        return C[np.ix_(pos, pos)]
    # ---------- first-order coefficient kappa (noise-free signal-subspace information) ----------
    def kappa(s, Mw=4096):
        Us, Un = s.subspaces(); Ab = s.Abar(Un); Ai = inv(Ab)
        idx = [i for i, p in enumerate(s.par) if p[0] != 's2']
        B = s.whittle(U=Us, sig2=0.0, Mw=Mw, idx=idx); nu = s.nu
        Bu, Buv, Bvv = B[:nu, :nu], B[:nu, nu:], B[nu:, nu:]
        Bs = Bu - Buv@solve(Bvv, Buv.T)
        kap = np.array([(Ai@Bs@Ai)[i, i]/Ai[i, i] for i in s.ith])
        return kap, Ab, Bu, Bs
    def B0_closed(s):
        Yp = np.linalg.pinv(s.Y); r = s.rho
        phi = np.array([[(1+abs(r[a_])**2-2*np.real(np.conj(r[a_])*r[b]))/(1-abs(r[a_])**2)
                         for b in range(s.K)] for a_ in range(s.K)])
        E = []
        for t, k, dy in s.par[:s.nu]:
            M = np.zeros((s.K, s.K), complex); M[:, k] = Yp@dy; E.append(M)
        return np.array([[2*np.real(np.trace(p@q)+np.sum(phi*p*q.conj())) for q in E] for p in E])

# ------------------------------- simulation -------------------------------
def gen(s, T, rng):
    S = np.empty((s.K, T), complex)
    for k, r in enumerate(s.rho):
        w = (rng.standard_normal(T+300)+1j*rng.standard_normal(T+300))/np.sqrt(2)
        S[k] = lfilter([np.sqrt(1-abs(r)**2)], [1, -r], w)[300:]
    return s.Y@S + np.sqrt(s.sig2/2)*(rng.standard_normal((N, T))+1j*rng.standard_normal((N, T)))

def jd(Ms, sweeps=200, tol=1e-13):        # Cardoso-Souloumiac Jacobi joint diagonalization (Hermitian)
    A = np.array(Ms, complex); K = A.shape[1]; V = np.eye(K, dtype=complex)
    for _ in range(sweeps):
        done = True
        for p in range(K-1):
            for q in range(p+1, K):
                g = np.stack([A[:, p, p]-A[:, q, q], A[:, p, q]+A[:, q, p], 1j*(A[:, q, p]-A[:, p, q])])
                e, vec = eigh(np.real(g@g.conj().T)); x, y, z = vec[:, -1]
                if x < 0: x, y, z = -x, -y, -z
                c = np.sqrt((1+x)/2); sn = (y-1j*z)/np.sqrt(2*(1+x))
                if abs(sn) > tol:
                    done = False; Gr = np.eye(K, dtype=complex)
                    Gr[p, p] = c; Gr[q, q] = c; Gr[p, q] = -np.conj(sn); Gr[q, p] = sn
                    V = V@Gr; A = np.einsum('ji,mjk,kl->mil', Gr.conj(), A, Gr)
        if done: break
    return V

def sobi(X, K, lags=(1,), mode='herm', nc=True):
    T = X.shape[1]; w, U = eigh(X@X.conj().T/T); o = np.argsort(w)[::-1]; w, U = w[o], U[:, o]
    s2 = w[K:].mean(); Us = U[:, :K]; D = np.sqrt(w[:K]-s2) if nc else np.sqrt(w[:K])
    Z = (Us/D).conj().T@X; Ms = []
    for L in lags:
        C = Z[:, L:]@Z[:, :-L].conj().T/(T-L)
        Ms.append((C+C.conj().T)/2)
        if mode == 'both': Ms.append((C-C.conj().T)/2j)
    if len(Ms) == 1: e, V = eigh(Ms[0]); V = V[:, np.argsort(e)[::-1]]
    else: V = jd(Ms)
    return (Us*D)@V

def match(Yh, Y):
    from itertools import permutations
    c = np.abs(Yh.conj().T@Y)/np.outer(np.linalg.norm(Yh, axis=0), np.linalg.norm(Y, axis=0))
    K = Y.shape[1]; best = max(permutations(range(K)), key=lambda p: sum(c[p[j], j] for j in range(K)))
    return Yh[:, list(best)]

def dml(yk, Yo, th0, proj=True, it=60):
    """per-group DML by Gauss-Newton (VarPro, Kaufman Jacobian) with backtracking; proj: project out Yo"""
    if proj and Yo.shape[1]: Q, _ = qr(Yo); Pp = lambda v: v-Q@(Q.conj().T@v)
    else: Pp = lambda v: v
    z = Pp(yk); th = th0.copy()
    def cost(t):
        A = Pp(np.stack([a(x) for x in t], 1)); QA, _ = qr(A); r = z-QA@(QA.conj().T@z)
        return np.real(np.vdot(r, r)), A, QA, r
    c0, A, QA, r = cost(th)
    for _ in range(it):
        Ad = Pp(np.stack([ad(x) for x in th], 1)); b = solve(A.conj().T@A, A.conj().T@z)
        F = Ad*b[None, :]; F = F-QA@(QA.conj().T@F)
        d = solve(np.real(F.conj().T@F), np.real(F.conj().T@r)); step = 1.0
        while step > 1e-6:
            c1, A1, QA1, r1 = cost(th+step*d)
            if c1 <= c0: break
            step /= 2
        if step <= 1e-6: break
        th = th+step*d; c0, A, QA, r = c1, A1, QA1, r1
        if np.max(np.abs(step*d)) < 1e-13: break
    return th
