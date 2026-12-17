"""Work 05: far-path removal blocks (direct injection, SINR window, optimal window).
First-order (asymptotic) theory in the effective SOBI-domain model of Sec. pdml."""
import numpy as np
from scipy.linalg import eigh
from math import comb
deg = np.pi/180

def sv(th, n):
    th = np.atleast_1d(np.asarray(th, float)); return np.exp(1j*np.pi*np.arange(n)[:, None]*np.sin(th)[None, :])
def dsv(th, n):
    th = np.atleast_1d(np.asarray(th, float)); return 1j*np.pi*np.cos(th)[None, :]*np.arange(n)[:, None]*sv(th, n)
def orth(X):
    if X.shape[1] == 0: return X
    U, s, _ = np.linalg.svd(X, full_matrices=False); return U[:, s > 1e-12*s[0]]
def pperp(X):
    U = orth(X); return np.eye(X.shape[0]) - U@U.conj().T
def RR(M): return np.vstack([M.real, M.imag])        # real stacking: Re(M^H e) = RR(M)^T [Re e; Im e]
def dB(x): return 10*np.log10(x)

class Scenario:
    """Main scenario of Sec. pdml: K=2 groups, centers -+3 deg, offsets (-2,2,-12,14) deg, work-04 alphas, ||y_k||^2 = N."""
    def __init__(s, N=16, off=(-2, 2, -12, 14), ctr=(-3, 3), alphas=None):
        s.N = N; off = np.array(off)*deg
        s.TH = [c*deg + off for c in ctr]
        al = alphas or [np.array([1, 0.9*np.exp(1j), 0.6*np.exp(-0.8j), 0.5*np.exp(2.2j)]),
                        np.array([1, 0.85*np.exp(-1.3j), 0.55*np.exp(0.5j), 0.45*np.exp(-2j)])]
        s.AL = []
        for k in range(len(s.TH)):
            y = sv(s.TH[k], N)@al[k]; s.AL.append(al[k]*np.sqrt(N)/np.linalg.norm(y))
        s.Y = np.stack([sv(s.TH[k], N)@s.AL[k] for k in range(len(s.TH))], 1)

C_, F_ = [0, 1], [2, 3]                                   # near-cluster / far indices within a group

class Group:
    def __init__(g, sc, k, s2=0.1, T=1000, margin=1.0, th=None, al=None, Ym=None):
        g.N = sc.N; N = g.N
        g.th = sc.TH[k].copy() if th is None else np.asarray(th, float)
        g.al = sc.AL[k].copy() if al is None else np.asarray(al, complex)
        g.Ym = np.delete(sc.Y, k, axis=1) if Ym is None else Ym
        g.A = sv(g.th, N); g.Dd = dsv(g.th, N)*g.al[None, :]
        y = g.A@g.al; g.gam = 1 + s2/np.linalg.norm(pperp(g.Ym)@y)**2; g.se2 = s2*g.gam/T
        g.X = np.hstack([g.A, g.Ym]); g.PX = pperp(g.X)
        g.H = np.real(g.Dd.conj().T@g.PX@g.Dd)               # joint PDML matrix (eq:pdml-Hk)
        g.C = g.se2/2*np.linalg.inv(g.H)                     # C_k/T
        g.Hcc = g.H[np.ix_(C_, C_)]; g.Hcf = g.H[np.ix_(C_, F_)]
        g.Vc = g.se2/2*np.linalg.inv(g.Hcc)                  # far angles known (oracle)
        g.K = np.linalg.solve(g.Hcc, g.Hcf)                  # far-to-near transfer
        g.sector = (g.th[C_].min()-margin*deg, g.th[C_].max()+margin*deg)
        g.Gjoint = np.linalg.solve(g.H, RR(g.PX@g.Dd).T)    # first-order map of joint PDML: dtheta = Gjoint @ xi
    # ---- first-order maps of the reduced (near-only) estimators: nuisance = [A_c, A_f, Y_-k, E] ----
    def reduced(g, E):
        """E: extra discarded directions (N x e, may be empty). Returns (Hw, map_noise, Kw) with
        dtheta_c = Hw^{-1}[ RR(Pi Dc)^T xi - Kw delta_f ],  Kw = Re(Dc^H Pi Df)."""
        Z = np.hstack([g.A, g.Ym, E]) if E is not None and E.shape[1] else np.hstack([g.A, g.Ym])
        Pi = pperp(Z); Dc, Df = g.Dd[:, C_], g.Dd[:, F_]
        Hw = np.real(Dc.conj().T@Pi@Dc); Kw = np.real(Dc.conj().T@Pi@Df)
        return Hw, RR(Pi@Dc), Kw
    def cov(g, E, model='same', Sf=None):
        """asymptotic covariance (T-scaled to the SOBI domain, i.e. divided by T) of the near-angle estimate."""
        Hw, Rn, Kw = g.reduced(E)
        if model == 'same':                                   # far input = far block of joint PDML on the same data
            Gm = np.linalg.solve(Hw, Rn.T - Kw@g.Gjoint[F_, :]); return g.se2/2*Gm@Gm.T
        Sf = g.C[np.ix_(F_, F_)] if Sf is None else Sf       # independent far input with covariance Sf
        Hi = np.linalg.inv(Hw); return g.se2/2*Hi + Hi@Kw@Sf@Kw.T@Hi
    def ratio(g, E, model='same', Sf=None):
        return np.diag(g.cov(E, model, Sf))/np.diag(g.C)[C_]

# ---------------- windows ----------------
def Rsector(n, sector):
    lo, hi = np.sin(sector[0]), np.sin(sector[1]); uc, W = (lo+hi)/2, (hi-lo)/2
    kk = np.arange(n)[:, None]-np.arange(n)[None, :]; return np.exp(1j*np.pi*kk*uc)*2*W*np.sinc(kk*W)
def null_basis(Cmat):        # orthonormal basis of null(Cmat^H)
    U, s, Vh = np.linalg.svd(Cmat.conj().T); r = int((s > 1e-12*max(s[0], 1e-300)).sum()); return Vh[r:].conj().T
def window_sinr(ns, sector, thf, Pf=None, lam=0.0, double=False):
    """lam>0: SINR window (principal gen. eigenvector of (Rp, Rn+lam I), point interferers);
       lam=0: its lam->0 limit (exact nulls); double=True: exact nulls of g and g' (robust window)."""
    Rp = Rsector(ns, sector)
    if lam > 0:
        Af = sv(thf, ns); Rn = Af@np.diag(Pf)@Af.conj().T
        w = eigh(Rp, Rn + lam*np.eye(ns))[1][:, -1]
    else:
        Cm = np.hstack([sv(thf, ns), dsv(thf, ns)]) if double else sv(thf, ns)
        Z = null_basis(Cm); w = Z@np.linalg.eigh(Z.conj().T@Rp@Z)[1][:, -1]
    w = w/np.linalg.norm(w); uc = np.sin(np.mean(sector))
    return w*np.exp(1j*np.angle(np.vdot(w, np.exp(1j*np.pi*np.arange(ns)*uc))))
def beam_matrix(w, stride, N):
    ns = len(w); nb = (N-ns)//stride+1; B = np.zeros((N, nb), complex)
    for m in range(nb): B[m*stride:m*stride+ns, m] = w
    return B
def discarded(B):            # orthonormal basis of S^perp = ker(B^H)
    return null_basis(B)
def extra_from_window(g, w, stride):
    """E = basis of S^perp minus the far steering vectors (projected), used in Group.reduced."""
    Sp = discarded(beam_matrix(w, stride, g.N)); Af = g.A[:, F_]
    E = pperp(Af)@Sp                      # Sp has orthonormal columns: keep directions with O(1) singular values only
    if E.shape[1] == 0: return E
    U, s, _ = np.linalg.svd(E, full_matrices=False); return U[:, s > 1e-8]

# ---------------- costs (CMA, leading order, per group) ----------------
def c_(m): return m**3/6 + m**2/2 + m
def cost_joint(G, N, K, Mk): return G*N*(2*K-1) + G*(G+1)*N/2 + comb(G, Mk)*c_(Mk)
def cost_direct(G, N, K, Mc, Mf, deriv=False):
    q = K-1 + Mf*(2 if deriv else 1)
    return G*N*(2*q+1) + G*(G+1)*N/2 + comb(G, Mc)*c_(Mc) + N*q*q
def cost_window(G, N, K, Mc, ns, stride, cE=4):
    nb = (N-ns)//stride+1; design = (cE+2)*ns**3
    beams = K*nb*ns; white = nb*ns + nb**3/6 + K*nb**2/2
    dic = G*(ns + nb + nb**2/2); proj = G*nb*(2*(K-1)+1); gram = G*(G+1)*nb/2
    return design + beams + white + dic + proj + gram + comb(G, Mc)*c_(Mc)
def cost_shared(N, K, T, L=1, cE=4): return N*(N+1)*T/2, cE*N**3 + K*N*T + L*K**2*T
