"""
Asymptotic information analysis of SOBI / AMUSE for independent coloured sources with coherent multipath.
All Fisher matrices are PER SAMPLE (multiply by T).  Parameters phi are real.
Layout of phi: [theta_{k,i} (K*M)] + per group k: [Re a_k2, Im a_k2, ..., Re a_kM, Im a_kM, P_k] + [sigma2] + [rho_1..rho_K if rho_unknown]
"""
import numpy as np
rad = np.pi/180
ALPHA_DEFAULT = np.array([[1, .8*np.exp(.9j), .5*np.exp(-1.7j), .4*np.exp(2.3j)],
                          [1, .7*np.exp(-1.2j), .6*np.exp(.5j), .3*np.exp(2.8j)]], complex)

class Model:
    def __init__(s, N=16, centers=(-3, 3), offs=(-2, 2, -12, 14), rhos=(0.7, -0.3), snr_db=10., sigma2=1.0,
                 alpha=None, rho_unknown=True, P=None, rho_complex=None):
        s.N, s.K, s.M = N, len(centers), len(offs)
        s.n = np.arange(N)
        s.rho = np.array(rhos, complex)
        s.rho_complex = bool(np.any(np.abs(s.rho.imag) > 0)) if rho_complex is None else rho_complex
        if not s.rho_complex: s.rho = s.rho.real.astype(float)
        s.rho_unknown = rho_unknown
        s.ang = np.array([[c+o for o in offs] for c in centers], float)*rad
        s.alpha = (ALPHA_DEFAULT[:s.K, :s.M] if alpha is None else np.array(alpha, complex)).copy()
        s.sigma2 = sigma2
        v = s.vk()
        if P is None:   # per-element SNR of each group = P_k ||v_k||^2/(N sigma2)
            s.P = np.array([sigma2*10**(snr_db/10)*N/np.vdot(v[:, k], v[:, k]).real for k in range(s.K)])
        else:
            s.P = np.array(P, float)
        s.nth = s.K*s.M
        s.idx_sig = s.nth + s.K*(2*(s.M-1)+1)
        s.nrho = (2*s.K if s.rho_complex else s.K) if rho_unknown else 0
        s.npar = s.idx_sig + 1 + s.nrho
        s._build()

    # ---------- structure ----------
    def a(s, th): return np.exp(1j*np.pi*s.n*np.sin(th))
    def da(s, th): return 1j*np.pi*s.n*np.cos(th)*s.a(th)
    def vk(s, ang=None, al=None):
        ang = s.ang if ang is None else ang; al = s.alpha if al is None else al
        return np.array([sum(al[k, i]*s.a(ang[k, i]) for i in range(s.M)) for k in range(s.K)]).T  # N x K
    def Ymat(s): return s.vk()*np.sqrt(s.P)[None, :]
    def group_cols(s, k):
        """indices of phi belonging to group k (angles, alphas, P_k)"""
        base = s.nth + k*(2*(s.M-1)+1)
        return list(range(k*s.M, (k+1)*s.M)) + list(range(base, base+2*(s.M-1)+1))
    def _build(s):
        N, K, M = s.N, s.K, s.M
        s.Y = s.Ymat()
        dY = np.zeros((s.npar, N, K), complex)
        for k in range(K):
            sp = np.sqrt(s.P[k])
            for i in range(M):
                dY[k*M+i, :, k] = sp*s.alpha[k, i]*s.da(s.ang[k, i])
            base = s.nth + k*(2*(M-1)+1)
            for i in range(1, M):
                dY[base+2*(i-1), :, k] = sp*s.a(s.ang[k, i])
                dY[base+2*(i-1)+1, :, k] = 1j*sp*s.a(s.ang[k, i])
            dY[base+2*(M-1), :, k] = s.Y[:, k]/(2*s.P[k])
        s.dY = dY
        # which params are rho
        s.idx_rho = list(range(s.idx_sig+1, s.idx_sig+1+s.nrho))
        # (source index, kind) of every rho parameter: kind 0 = real rho / Re rho, 1 = Im rho
        s.rho_map = ([(k, 0) for k in range(K)] if not s.rho_complex else [(k, c) for k in range(K) for c in (0, 1)]) if s.rho_unknown else []

    # ---------- second-order structure (unit-power AR(1) sources, real rho) ----------
    def rho_tau(s, tau):
        """rho_k(tau) = E[s_k(t+tau) s_k^*(t)];  rho(-tau) = conj(rho(tau))"""
        return s.rho**tau if tau >= 0 else np.conj(s.rho)**(-tau)
    def drho_param(s, tau, k, kind):
        """derivative of rho_k(tau) w.r.t. the rho-parameter (k, kind)"""
        t = abs(tau)
        if t == 0: return 0.0
        if tau > 0: base = t*s.rho[k]**(t-1); return base if kind == 0 else 1j*base
        base = t*np.conj(s.rho[k])**(t-1); return base if kind == 0 else -1j*base
    def R(s, tau):
        out = (s.Y*s.rho_tau(tau)[None, :])@s.Y.conj().T
        if tau == 0: out = out + s.sigma2*np.eye(s.N)
        return out
    def dR(s, tau):
        """npar x N x N"""
        D = s.rho_tau(tau)
        A = np.einsum('pnk,mk->pnm', s.dY*D[None, None, :], s.Y.conj())        # dY D Y^H
        B = np.einsum('nk,pmk->pnm', s.Y*D[None, :], s.dY.conj())              # Y D dY^H
        out = A+B
        if tau == 0: out[s.idx_sig] += np.eye(s.N)
        for (k, kind), p in zip(s.rho_map, s.idx_rho):
            out[p] += s.drho_param(tau, k, kind)*np.outer(s.Y[:, k], s.Y[:, k].conj())
        return out
    def spec(s, w):
        """unit-power AR(1) spectra f_k(w) (K x W) and derivatives w.r.t. each rho-parameter (nrho x W)"""
        r = s.rho[:, None]
        den = np.abs(1-r*np.exp(-1j*w)[None, :])**2
        f = (1-np.abs(r)**2)/den
        df = []
        for (k, kind) in s.rho_map:
            a, b = s.rho[k].real, s.rho[k].imag
            if kind == 0: dnum, dden = -2*a, -2*np.cos(w)+2*a
            else: dnum, dden = -2*b, -2*np.sin(w)+2*b
            df.append((dnum*den[k]-(1-abs(s.rho[k])**2)*dden)/den[k]**2)
        return f, np.array(df).reshape(len(s.rho_map), len(w))
    def interp_c(s):
        """c_{k,inf} = int 1/f_k dw/2pi = (1+|rho|^2)/(1-|rho|^2) for AR(1)"""
        a = np.abs(s.rho)**2
        return (1+a)/(1-a)

# ---------------- full data (Whittle) ----------------
def J_full(m, ngrid=4096, split=False, chunk=256):
    """Whittle information (per sample), computed in frequency chunks to bound memory"""
    w_all = 2*np.pi*(np.arange(ngrid)+0.5)/ngrid
    Y = m.Y; N = m.N; J = np.zeros((m.npar, m.npar))
    for i0 in range(0, ngrid, chunk):
        w = w_all[i0:i0+chunk]
        f, df = m.spec(w)
        S = np.einsum('nk,kw,mk->wnm', Y, f, Y.conj()) + m.sigma2*np.eye(N)[None]
        Si = np.linalg.inv(S)
        A = np.einsum('pnk,kw,mk->pwnm', m.dY, f, Y.conj())
        dS = A + np.conj(np.transpose(A, (0, 1, 3, 2)))
        dS[m.idx_sig] += np.eye(N)[None]
        for i, ((k, kind), p) in enumerate(zip(m.rho_map, m.idx_rho)):
            dS[p] += df[i][:, None, None]*np.outer(Y[:, k], Y[:, k].conj())[None]
        B = np.einsum('wab,pwbc->pwac', Si, dS)
        J += np.einsum('pwab,qwba->pq', B, B).real
    return J/ngrid

# ---------------- sample-covariance statistics (Bartlett) ----------------
def stat_coords(N, L):
    """non-redundant real coordinates of z=[vec R0,...,vec RL] (row-major), returned as (index into complex z, part 0=Re 1=Im)"""
    sel = []
    for i in range(N): sel.append((i*N+i, 0))
    for i in range(N):
        for j in range(i+1, N): sel += [(i*N+j, 0), (i*N+j, 1)]
    for u in range(1, L+1):
        for i in range(N):
            for j in range(N): sel += [(u*N*N+i*N+j, 0), (u*N*N+i*N+j, 1)]
    return sel

def bartlett(Rfun, N, L, Mtr=100):
    """T*Cov and T*PseudoCov of complex z=[vec Rhat(0..L)] for circular Gaussian process with lag covariance Rfun(m)"""
    off = Mtr+L+1
    Rm = np.array([Rfun(m) for m in range(-off, off+1)])
    ms = np.arange(-Mtr, Mtr+1)
    nz = (L+1)*N*N
    C = np.zeros((nz, nz), complex); P = np.zeros((nz, nz), complex)
    for u in range(L+1):
        for w_ in range(L+1):
            A = Rm[ms+u-w_+off]; B = Rm[ms+off]
            C[u*N*N:(u+1)*N*N, w_*N*N:(w_+1)*N*N] = np.einsum('mik,mjl->ijkl', A, B.conj()).reshape(N*N, N*N)
            A2 = Rm[ms+u+off]; B2 = Rm[w_-ms+off]
            P[u*N*N:(u+1)*N*N, w_*N*N:(w_+1)*N*N] = np.einsum('mil,mkj->ijkl', A2, B2).reshape(N*N, N*N)
    return C, P

def real_cov(C, P, sel):
    iz = np.array([a for a, _ in sel]); pt = np.array([b for _, b in sel])
    Cs = C[np.ix_(iz, iz)]; Ps = P[np.ix_(iz, iz)]
    RR = 0.5*(Cs+Ps).real; RI = 0.5*(Ps-Cs).imag; IR = 0.5*(Ps+Cs).imag; II = 0.5*(Cs-Ps).real
    out = np.where(pt[:, None] == 0, np.where(pt[None, :] == 0, RR, RI), np.where(pt[None, :] == 0, IR, II))
    return out

def real_vec(z, sel):
    return np.array([z[a].real if b == 0 else z[a].imag for a, b in sel])

def stats_setup(m, L, U=None, Mtr=100):
    """returns Omega (real T*cov of xi), D (dxi/dphi), sel, for statistics expressed in basis U (x' = U^H x)."""
    N = m.N
    U = np.eye(N) if U is None else U
    Rfun = lambda t: U.conj().T@m.R(t)@U
    C, P = bartlett(Rfun, N, L, Mtr)
    sel = stat_coords(N, L)
    Om = real_cov(C, P, sel)
    dz = np.concatenate([np.einsum('ab,pbc,cd->pad', U.conj().T, m.dR(t), U).reshape(m.npar, -1) for t in range(L+1)], axis=1)
    D = np.array([real_vec(dz[p], sel) for p in range(m.npar)]).T
    return Om, D, sel

def info(D, Om, rcond=1e-12):
    return D.T@np.linalg.lstsq(Om, D, rcond=rcond)[0]

# ---------------- SOBI ----------------
def jd2(Hs):
    G = np.zeros((3, 3))
    for A in Hs:
        h = np.array([A[0, 0]-A[1, 1], A[0, 1]+A[1, 0], 1j*(A[1, 0]-A[0, 1])])
        G += np.real(np.outer(h, h.conj()))
    w, V = np.linalg.eigh(G); x, y, z = V[:, -1]
    if x < 0: x, y, z = -x, -y, -z
    r = np.sqrt(x*x+y*y+z*z); c = np.sqrt((x+r)/(2*r)); sn = (y-1j*z)/np.sqrt(2*r*(x+r))
    return np.array([[c, -np.conj(sn)], [sn, c]])

def sobi(R0, Rs, K=2, full=False, use_antiherm=False):
    """noise-corrected SOBI.  L=1 (AMUSE): exact eigendecomposition of the whitened Hermitian lag-1 matrix, any K.
       L>1: closed-form Cardoso-Souloumiac JD (K=2).  Returns Yhat (N x K, first entry real>0), sigma2hat"""
    N = R0.shape[0]; R0 = (R0+R0.conj().T)/2
    lam, U = np.linalg.eigh(R0); sig2 = lam[:N-K].mean()
    Us = U[:, N-K:]; ls = lam[N-K:]-sig2
    W = Us/np.sqrt(ls)
    Ms = [W.conj().T@R@W for R in Rs]
    Hs = [(C+C.conj().T)/2 for C in Ms]
    if use_antiherm:      # complex (Doppler) sources: jointly diagonalize Hermitian and anti-Hermitian parts (K=2, closed form)
        assert K == 2
        Hs2 = Hs+[(C-C.conj().T)/(2j) for C in Ms]
        Q = jd2(Hs2)
        d = np.array([np.real((Q.conj().T@Hs[0]@Q)[k, k]) for k in range(K)])
        o = np.argsort(-d); Q = Q[:, o]; d = d[o]
        Yh = (Us*np.sqrt(ls))@Q
        Yh = Yh*np.exp(-1j*np.angle(Yh[0]))[None, :]
        return (Yh, sig2, d) if full else (Yh, sig2)
    if len(Hs) == 1:
        d, Q = np.linalg.eigh(Hs[0])
    else:
        assert K == 2, 'unweighted JD implemented for K=2 only'
        Q = jd2(Hs)
        d = np.array([np.real((Q.conj().T@Hs[0]@Q)[k, k]) for k in range(K)])
    o = np.argsort(-d); Q = Q[:, o]; d = d[o]
    Yh = (Us*np.sqrt(ls))@Q
    Yh = Yh*np.exp(-1j*np.angle(Yh[0]))[None, :]
    return (Yh, sig2, d) if full else (Yh, sig2)

def omega_vec(Yh, sig2):
    out = []
    for k in range(Yh.shape[1]):
        y = Yh[:, k]; out += [y[0].real]+list(y[1:].real)+list(y[1:].imag)
    return np.array(out+[sig2])

def mats_from_xi(xi, N, L, sel):
    z = np.zeros((L+1)*N*N, complex)
    for val, (a, b) in zip(xi, sel):
        z[a] += val if b == 0 else 1j*val
    R0 = z[:N*N].reshape(N, N)
    R0 = R0 + np.triu(R0, 1).conj().T
    Rs = [z[u*N*N:(u+1)*N*N].reshape(N, N) for u in range(1, L+1)]
    return R0, Rs

def sobi_jacobian(m, L, sel, h=1e-6, **kw):
    N = m.N
    z = np.concatenate([m.R(t).ravel() for t in range(L+1)])
    xi = real_vec(z, sel)
    f = lambda x: omega_vec(*sobi(*mats_from_xi(x, N, L, sel), K=m.K, **kw))
    w0 = f(xi)
    cols = []
    for j in range(len(xi)):
        hp = h*max(1., abs(xi[j])); ep = xi.copy(); em = xi.copy(); ep[j] += hp; em[j] -= hp
        cols.append((f(ep)-f(em))/(2*hp))
    return np.array(cols).T, w0

def omega_true(m):
    return omega_vec(m.Y*np.exp(-1j*np.angle(m.Y[0]))[None, :], m.sigma2)

# ---------------- CRB helpers ----------------
def crb(J, keep=None, tol=1e-9):
    """CRB = inverse of J. Parameters whose information row is (numerically) zero are dropped automatically
    (zero-information nuisance that does not couple); 'keep' forces a subset (others treated as KNOWN)."""
    keep = list(range(J.shape[0])) if keep is None else keep
    Jk = J[np.ix_(keep, keep)]
    sc = np.sqrt(np.abs(np.diag(Jk)))
    nz = [i for i in range(len(keep)) if np.abs(Jk[i]).max() > tol*np.abs(Jk).max()]
    out = np.full(Jk.shape, np.nan)
    out[np.ix_(nz, nz)] = np.linalg.inv(Jk[np.ix_(nz, nz)])
    return out

def loss_db(J_ref, J_sub, nth, keep=None):
    keep = list(range(J_ref.shape[0])) if keep is None else keep
    a = np.diag(crb(J_ref, keep))[:nth]; b = np.diag(crb(J_sub, keep))[:nth]
    return 10*np.log10(b/a)

# ---------------- generic phi -> model quantities (for FD checks and estimators) ----------------
def unpack(m, phi):
    K, M = m.K, m.M
    ang = phi[:K*M].reshape(K, M); al = m.alpha.copy(); P = np.zeros(K); idx = K*M
    for k in range(K):
        for i in range(1, M):
            al[k, i] = phi[idx]+1j*phi[idx+1]; idx += 2
        P[k] = phi[idx]; idx += 1
    sig2 = phi[idx]; idx += 1
    if not m.rho_unknown: rho = m.rho
    elif m.rho_complex: rho = phi[idx:idx+2*K:2]+1j*phi[idx+1:idx+2*K:2]
    else: rho = phi[idx:idx+K]
    return ang, al, P, sig2, rho

def pack(m):
    e = list(m.ang.ravel())
    for k in range(m.K):
        for i in range(1, m.M): e += [m.alpha[k, i].real, m.alpha[k, i].imag]
        e.append(m.P[k])
    e.append(m.sigma2)
    if m.rho_unknown:
        if m.rho_complex:
            for r in m.rho: e += [r.real, r.imag]
        else: e += list(m.rho)
    return np.array(e)

def R_phi(m, phi, tau):
    ang, al, P, sig2, rho = unpack(m, phi)
    Y = m.vk(ang, al)*np.sqrt(P)[None, :]
    rt = rho**tau if tau >= 0 else np.conj(rho)**(-tau)
    out = (Y*rt[None, :])@Y.conj().T
    return out + (sig2*np.eye(m.N) if tau == 0 else 0)

def Y_phi(m, phi):
    ang, al, P, sig2, rho = unpack(m, phi)
    return m.vk(ang, al)*np.sqrt(P)[None, :]

# ---------------- signal/noise-subspace block decomposition ----------------
def eig_basis(m):
    lam, U = np.linalg.eigh(m.R(0))
    K = m.K
    Us = U[:, ::-1][:, :K]; Un = U[:, ::-1][:, K:]
    return np.concatenate([Us, Un], axis=1), Us, Un

def block_labels(N, K, L, sel):
    lab = []
    for a, _ in sel:
        u, r = divmod(a, N*N); i, j = divmod(r, N)
        si, sj = i < K, j < K
        lab.append('SS' if (si and sj) else ('NN' if (not si and not sj) else 'SN'))
    return np.array(lab)

def Xi_window(m, W):
    """covariance of the LMMSE estimate of s(t) from {U_s^H x(t-tau): tau in W}  (= {x_s(t+tau)} for symmetric W)
       Xi = c Gamma^{-1} c^H,  c = [D_tau Y_s^H]_tau,  Gamma_{tau1,tau2} = R_ss(tau2-tau1)"""
    _, Us, _ = eig_basis(m)
    Ys = Us.conj().T@m.Y
    Rss = lambda t: Us.conj().T@m.R(t)@Us
    c = np.concatenate([(m.rho_tau(t)[:, None]*Ys.conj().T) for t in W], axis=1)
    G = np.block([[Rss(t2-t1) for t2 in W] for t1 in W])
    return c@np.linalg.solve(G, c.conj().T)

def Xi_full(m, ngrid=8192):
    _, Us, _ = eig_basis(m)
    Ys = Us.conj().T@m.Y
    w = 2*np.pi*(np.arange(ngrid)+0.5)/ngrid
    f, _ = m.spec(w)
    Sss = np.einsum('ak,kw,bk->wab', Ys, f, Ys.conj()) + m.sigma2*np.eye(m.K)[None]
    X = np.einsum('kw,ak,wab,bl,lw->wkl', f, Ys.conj(), np.linalg.inv(Sss), Ys, f)
    return X.mean(0)

def J_SN_closed(m, Xi):
    _, Us, Un = eig_basis(m)
    Dl = np.einsum('na,pnk->pak', Un.conj(), m.dY)   # U_n^H dY_p
    # J_pq = (2/sigma2) Re tr( Xi Dl_q^H Dl_p )
    return (2/m.sigma2)*np.einsum('kl,qal,pak->pq', Xi, Dl.conj(), Dl).real

# ---------------- high-level analysis ----------------
def theta_crb_diag(J, nth, drop=()):
    keep = [p for p in range(J.shape[0]) if p not in drop]
    return np.diag(np.linalg.inv(J[np.ix_(keep, keep)]))[:nth]

def sobi_info(m, L, h=1e-6, **kw):
    """J_r(L) and J_SOBI(L) (delta method, FD Jacobian of the actual SOBI map) plus SOBI output covariance"""
    Om, D, sel = stats_setup(m, L)
    Jr = info(D, Om)
    G, w0 = sobi_jacobian(m, L, sel, h, **kw)
    GD = G@D; Sw = G@Om@G.T
    Jo = info(GD, Sw)
    return dict(Jr=Jr, Jo=Jo, GD=GD, Sw=Sw)

def sep_crb_diag(m, GD, Sw):
    """per-group (separate) minimum-distance on yhat_k with its marginal covariance"""
    nk = 2*m.N-1; out = np.zeros(m.nth)
    for k in range(m.K):
        rows = np.arange(k*nk, (k+1)*nk); cols = m.group_cols(k)
        Dk = GD[np.ix_(rows, cols)]
        Jk = info(Dk, Sw[np.ix_(rows, rows)])
        out[k*m.M:(k+1)*m.M] = np.diag(np.linalg.inv(Jk))[:m.M]
    return out

def eps_SN(m):
    X0 = Xi_window(m, [0]); Xf = Xi_full(m)
    w, V = np.linalg.eigh(X0); Xm = V@np.diag(w**-0.5)@V.conj().T
    return np.linalg.eigvalsh(Xm@(Xf-X0)@Xm).max()

def eps_SN_bound(m):
    """non-asymptotic upper bound via operator Jensen: Xi_inf - Xi_0 <= s2[(G+s2)^-1 - (G+s2 C)^-1]"""
    s2 = m.sigma2; G = m.Y.conj().T@m.Y; K = m.K
    C = np.diag(m.interp_c())
    B = s2*(np.linalg.inv(G+s2*np.eye(K))-np.linalg.inv(G+s2*C)); B = (B+B.conj().T)/2
    X0 = Xi_window(m, [0]); w, V = np.linalg.eigh(X0); Xm = V@np.diag(w**-0.5)@V.conj().T
    return np.linalg.eigvalsh(Xm@B@Xm).max()

# ---------------- complete non-asymptotic bound for AMUSE (Theorem 6) ----------------
def schur_drop(J, drop):
    """Schur complement of J eliminating the parameters 'drop' (they become nuisance)"""
    keep = [p for p in range(J.shape[0]) if p not in drop]
    if not drop: return J
    A = J[np.ix_(keep, keep)]; B = J[np.ix_(keep, drop)]; C = J[np.ix_(drop, drop)]
    return A-B@np.linalg.solve(C, B.T)

def gen_eig_max(Delta, J):
    w, V = np.linalg.eigh((J+J.T)/2); Jm = V@np.diag(w**-0.5)@V.T
    return np.linalg.eigvalsh(Jm@((Delta+Delta.T)/2)@Jm).max()

def amuse_bound_terms(m, JX=None):
    """real rho, L=1.  Returns dict with the exact relative CRB increase (max over angles) of AMUSE w.r.t. J_X and the
       terms of the bound  CRB_AMUSE <= (1 + eps_SN + eta_S) CRB_X  <= (1 + epsbar + eta_S) CRB_X  (Loewner)."""
    JX = J_full(m) if JX is None else JX
    Om, D, sel = stats_setup(m, 1); Jr = info(D, Om)
    X0, X1, Xf = Xi_window(m, [0]), Xi_window(m, [-1, 0, 1]), Xi_full(m)
    dSN1 = J_SN_closed(m, X1-X0); dSNf = J_SN_closed(m, Xf-X0)
    drop = m.idx_rho
    JXp = schur_drop(JX, drop); JSp = schur_drop(Jr-dSN1, drop)
    keep = [p for p in range(m.npar) if p not in drop]
    dSNp = dSNf[np.ix_(keep, keep)]
    DeltaS = JXp-JSp-dSNp
    cX = np.diag(np.linalg.inv(JXp))[:m.nth]; cS = np.diag(np.linalg.inv(JSp))[:m.nth]
    return dict(actual=(cS/cX-1).max(), eps_tot=gen_eig_max(JXp-JSp, JSp), eps_SN=eps_SN(m), epsbar=eps_SN_bound(m),
                eta_S=gen_eig_max(DeltaS, JSp), minEigDeltaS=np.linalg.eigvalsh((DeltaS+DeltaS.T)/2).min()/np.abs(JXp).max(),
                normDeltaS=np.abs(DeltaS).max())

def J_SS_full(m, ngrid=4096):
    """in-subspace (S-family) part of the Whittle information: int tr(S_ss^-1 dS_ss S_ss^-1 dS_ss)"""
    _, Us, _ = eig_basis(m)
    w = 2*np.pi*(np.arange(ngrid)+0.5)/ngrid
    f, df = m.spec(w); Y = m.Y; Ys = Us.conj().T@Y; dYs = np.einsum('na,pnk->pak', Us.conj(), m.dY)
    S = np.einsum('ak,kw,bk->wab', Ys, f, Ys.conj())+m.sigma2*np.eye(m.K)[None]
    A = np.einsum('pak,kw,bk->pwab', dYs, f, Ys.conj()); dS = A+np.conj(np.transpose(A, (0, 1, 3, 2)))
    dS[m.idx_sig] += np.eye(m.K)[None]
    for i, ((k, kind), p) in enumerate(zip(m.rho_map, m.idx_rho)):
        dS[p] += df[i][:, None, None]*np.outer(Ys[:, k], Ys[:, k].conj())[None]
    B = np.einsum('wab,pwbc->pwac', np.linalg.inv(S), dS)
    return np.einsum('pwab,qwba->pq', B, B).real/ngrid

def J_SS_input(m, L):
    U, Us, Un = eig_basis(m)
    Om, D, sel = stats_setup(m, L, U=U); lab = block_labels(m.N, m.K, L, sel)
    return info(D[lab == 'SS'], Om[np.ix_(lab == 'SS', lab == 'SS')])

def gen_eig_max_scaled(Delta, J):
    d = 1/np.sqrt(np.abs(np.diag(J))); Js = J*np.outer(d, d); Ds = Delta*np.outer(d, d)
    return gen_eig_max(Ds, Js)

def amuse_bound_terms2(m, JX=None):
    """numerically stable version: Delta_S computed from the O(1) in-subspace informations"""
    b = amuse_bound_terms(m, JX)
    drop = m.idx_rho; keep = [p for p in range(m.npar) if p not in drop]
    DS = schur_drop(J_SS_full(m), drop)-schur_drop(J_SS_input(m, 1), drop)
    JXp = schur_drop(J_full(m) if JX is None else JX, drop)
    Om, D, sel = stats_setup(m, 1); Jr = info(D, Om)
    X0, X1 = Xi_window(m, [0]), Xi_window(m, [-1, 0, 1])
    JSp = schur_drop(Jr-J_SN_closed(m, X1-X0), drop)
    X0f = Xi_full(m); dSNf = J_SN_closed(m, X0f-X0)[np.ix_(keep, keep)]
    b['eta_S'] = gen_eig_max_scaled(DS, JSp); b['eps_tot'] = gen_eig_max_scaled(DS+dSNf, JSp)
    b['minEigDeltaS'] = np.linalg.eigvalsh((DS+DS.T)/2).min()/np.abs(DS).max()
    b['normDeltaS_scaled'] = np.abs(DS*np.outer(1/np.sqrt(np.abs(np.diag(JSp))), 1/np.sqrt(np.abs(np.diag(JSp))))).max()
    return b
