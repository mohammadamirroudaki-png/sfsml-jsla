"""Lower branch (work 06): phase-monopulse lobe iteration after SOBI.

Notation follows sec:pdml / sec:win of the paper:
  a(th)_n = exp(j*pi*(n-1)*sin th), n=1..N ; J_1 selects elements 1..Ns, J_2 elements l+1..l+Ns (Ns=N-l)
  so J_2 a(th) = exp(j*pi*l*u) a_s(th), u = sin th.
Window operator Pi (Ns x Ns, Hermitian): psi_i = Pi a_s(th_i); Psi = Pi A_s(th_hat).
Lobe update (one path i): mu_s = (Psi^H A_s)^{-1} Psi^H J_s y ; u_i <- u_i + wrap(arg(mu_2i mu_1i^*) - pi l u_i)/(pi l).
"""
import numpy as np

d2r = np.pi / 180

# ----------------------------------------------------------------- steering
def steer(N, th):
    n = np.arange(N)[:, None]
    return np.exp(1j * np.pi * n * np.sin(np.atleast_1d(th))[None, :])

def dsteer(N, th):
    th = np.atleast_1d(th); n = np.arange(N)[:, None]
    return 1j * np.pi * n * np.cos(th)[None, :] * np.exp(1j * np.pi * n * np.sin(th)[None, :])

def Pperp(Q, tol=1e-10):
    """orthogonal projector onto R(Q)^perp with an ABSOLUTE rank threshold (lesson 14)."""
    if Q.shape[1] == 0:
        return np.eye(Q.shape[0], dtype=complex)
    U, s, _ = np.linalg.svd(Q / np.maximum(np.linalg.norm(Q, axis=0), 1e-300), full_matrices=False)
    U = U[:, s > tol]
    return np.eye(Q.shape[0]) - U @ U.conj().T

def wrap(x):
    return np.angle(np.exp(1j * x))

# ----------------------------------------------------------------- scenario
def scenario(N=16, Delta=6.0, offs=(-2, 2, -12, 14)):
    """work-04 alphas; y_k normalised to ||y_k||^2 = N (SNR = 1/sigma^2 per element and group)."""
    a1 = np.array([1, 0.9 * np.exp(1j), 0.6 * np.exp(-0.8j), 0.5 * np.exp(2.2j)])
    a2 = np.array([1, 0.85 * np.exp(-1.3j), 0.55 * np.exp(0.5j), 0.45 * np.exp(-2j)])
    ths = [(-Delta / 2 + np.array(offs)) * d2r, (Delta / 2 + np.array(offs)) * d2r]
    als = [a1, a2]
    out = []
    for th, al in zip(ths, als):
        y = steer(N, th) @ al
        c = np.sqrt(N) / np.linalg.norm(y)
        out.append((th, al * c))
    return out  # list of (theta (rad), alpha) per group

def random_geometry(rng, K=2, min_near=1.0, near_half=3.0, far_lo=8, far_hi=20):
    D = rng.uniform(4, 12); cen = (np.arange(K) - (K - 1) / 2) * D
    groups = []
    while True:
        groups = []
        for k in range(K):
            c = np.sort(rng.uniform(-near_half, near_half, 2))
            if c[1] - c[0] < min_near:
                break
            far = rng.uniform(far_lo, far_hi, 2) * rng.choice([-1, 1], 2)
            th = (cen[k] + np.r_[c, far]) * d2r
            al = np.r_[1, rng.uniform(0.4, 1, 3)] * np.exp(1j * np.r_[0, rng.uniform(0, 2 * np.pi, 3)])
            groups.append((th, al))
        if len(groups) == K:
            allth = np.concatenate([g[0] for g in groups])
            if np.min(np.diff(np.sort(allth))) > 0.3 * d2r:
                return groups

# ----------------------------------------------------------------- windows
def Pi_projector(Ns, C):
    """exact nulls: Pi = P^perp_C (C: Ns x r constraint matrix)."""
    return Pperp(C)

def constraints(N, ell, th_null, double=True, Yother=None):
    """columns: a_s(th_f) [, d a_s/d th (th_f)] for every nulled path; J_1 y_a, J_2 y_a for other groups."""
    Ns = N - ell
    cols = [steer(Ns, th_null)]
    if double:
        cols.append(dsteer(Ns, th_null))
    if Yother is not None and Yother.shape[1] > 0:
        cols += [Yother[:Ns, :], Yother[ell:ell + Ns, :]]
    return np.hstack(cols)

def Pi_cmt(Ns, th_f, p_f, delta, eps):
    """fast variant: (R~ + eps I)^{-1}, R~ = [sum_f p_f a_s a_s^H] o S(delta) (covariance-matrix taper)."""
    m = np.arange(Ns)
    R = np.zeros((Ns, Ns), complex)
    for t, p in zip(np.atleast_1d(th_f), np.atleast_1d(p_f)):
        a = steer(Ns, t)
        R += p * (a @ a.conj().T)
    if delta > 0:
        R = R * np.sinc(delta * (m[:, None] - m[None, :]))
    return np.linalg.inv(R + eps * np.eye(Ns))

# ----------------------------------------------------------------- lobe iteration
def lobe_update(th, y, Pi, ell, order='GS'):
    """one sweep over the paths of the lobe. Pi Hermitian. Returns new angles."""
    N = y.size; Ns = N - ell
    z1 = Pi @ y[:Ns]; z2 = Pi @ y[ell:ell + Ns]          # Psi^H J_s y = A_s^H (Pi J_s y)
    th = np.array(th, float).copy(); new = th.copy()
    for i in range(th.size):
        cur = new if order == 'GS' else th
        A = steer(Ns, cur)
        G = A.conj().T @ (Pi @ A)
        m1 = np.linalg.solve(G, A.conj().T @ z1)[i]
        m2 = np.linalg.solve(G, A.conj().T @ z2)[i]
        u0 = np.sin(cur[i])
        u = u0 + wrap(np.angle(m2 * np.conj(m1)) - np.pi * ell * u0) / (np.pi * ell)
        new[i] = np.arcsin(np.clip(u, -1, 1))
    return new

def run_lobe(th0, y, Pi, ell, order='GS', tol=1e-9, maxit=200):
    th = np.array(th0, float); hist = [th.copy()]
    for it in range(1, maxit + 1):
        new = lobe_update(th, y, Pi, ell, order)
        hist.append(new.copy())
        if np.max(np.abs(new - th)) < tol:
            return new, it, np.array(hist), True
        th = new
    return th, maxit, np.array(hist), False

# ----------------------------------------------------------------- closed forms (Theorem lb-lobe, Prop lb-decouple, Thm lb-asy)
def jacobian_cf(th, al, Pi, ell):
    """within-lobe Jacobian of the Jacobi map at the noise-free fixed point (exact nulls assumed)."""
    Ns = Pi.shape[0]; m = th.size
    A = steer(Ns, th); dA = dsteer(Ns, th)
    G0 = A.conj().T @ Pi @ A
    u = np.sin(th); J = np.zeros((m, m))
    for j in range(m):
        g = np.linalg.solve(G0, A.conj().T @ Pi @ dA[:, j])
        for i in range(m):
            if i == j:
                continue
            J[i, j] = np.imag(g[i] * (al[j] / al[i]) * (1 - np.exp(1j * np.pi * ell * (u[j] - u[i])))) / (np.pi * ell * np.cos(th[i]))
    return J

def cross_cf(th_lobe, al_lobe, th_out, al_out, Pi, ell):
    """first-order coupling d th_lobe / d th_out (out-of-lobe path whose null follows its estimate):
    Pi(delta) annihilates a_s(th_out+delta) -> leakage -delta * psi^H a_s'(th_out)."""
    Ns = Pi.shape[0]
    A = steer(Ns, th_lobe); G0 = A.conj().T @ Pi @ A
    u = np.sin(th_lobe); uo = np.sin(np.atleast_1d(th_out))
    Cx = np.zeros((th_lobe.size, uo.size))
    dAo = dsteer(Ns, th_out)
    for f in range(uo.size):
        h = np.linalg.solve(G0, A.conj().T @ Pi @ dAo[:, f])
        for i in range(th_lobe.size):
            Cx[i, f] = np.imag(h[i] * (al_out[f] / al_lobe[i]) * (1 - np.exp(1j * np.pi * ell * (uo[f] - u[i])))) / (np.pi * ell * np.cos(th_lobe[i]))
    return Cx

def gs_matrix(J):
    L = np.tril(J, -1); U = np.triu(J, 1)
    return np.linalg.solve(np.eye(J.shape[0]) - L, U)

def error_functionals(N, th, al, Pi, ell):
    """D (N x m): first-order angle error = Im(D^H e) for a data perturbation e (Jacobi map, one step)."""
    Ns = N - ell; m = th.size
    A = steer(Ns, th); G0 = A.conj().T @ Pi @ A
    V = np.linalg.solve(G0, A.conj().T @ Pi)        # rows v_i^H  (m x Ns)
    J1 = np.zeros((Ns, N)); J1[:, :Ns] = np.eye(Ns)
    J2 = np.zeros((Ns, N)); J2[:, ell:ell + Ns] = np.eye(Ns)
    u = np.sin(th); D = np.zeros((N, m), complex)
    for i in range(m):
        row = V[i] @ (np.exp(-1j * np.pi * ell * u[i]) * J2 - J1) / (al[i] * np.pi * ell * np.cos(th[i]))
        D[:, i] = row.conj()
    return D

def lb_cov(N, th, al, Pi, ell, Sigma_e):
    """asymptotic covariance of the converged lobe estimate for data error e with E[ee^H]=Sigma_e (circular)."""
    J = jacobian_cf(th, al, Pi, ell)
    D = error_functionals(N, th, al, Pi, ell)
    M = np.linalg.inv(np.eye(th.size) - J)
    return M @ (0.5 * np.real(D.conj().T @ Sigma_e @ D)) @ M.T

def pdml_C(N, th, al, Yother, s2):
    """C_k = sigma^2 gamma_k /2 H_k^{-1} (eq. pdml-C), angles of the whole group."""
    A = steer(N, th); Dd = dsteer(N, th) * al[None, :]
    y = A @ al
    Q = np.hstack([A, Yother])
    H = np.real(Dd.conj().T @ Pperp(Q) @ Dd)
    gam = 1 + s2 / np.linalg.norm(Pperp(Yother) @ y) ** 2
    return s2 * gam / 2 * np.linalg.inv(H), gam

# ----------------------------------------------------------------- spectrum / initialisation
def periodogram_peaks(y, ngrid=40001):
    N = y.size; u = np.linspace(-1, 1, ngrid)
    P = np.abs(np.exp(-1j * np.pi * np.arange(N)[None, :] * u[:, None]) @ y) ** 2 / N ** 2
    pk = np.where((P[1:-1] > P[:-2]) & (P[1:-1] > P[2:]))[0] + 1
    return u[pk], P[pk]

# ----------------------------------------------------------------- data + SOBI
def ar1(rng, rho, T):
    e = (rng.standard_normal(T + 200) + 1j * rng.standard_normal(T + 200)) / np.sqrt(2)
    s = np.zeros(T + 200, complex)
    for t in range(1, T + 200):
        s[t] = rho * s[t - 1] + np.sqrt(1 - rho ** 2) * e[t]
    return s[200:]

def gen_data(rng, Y, rhos, s2, T):
    N, K = Y.shape
    S = np.vstack([ar1(rng, r, T) for r in rhos])
    n = np.sqrt(s2 / 2) * (rng.standard_normal((N, T)) + 1j * rng.standard_normal((N, T)))
    return Y @ S + n

def joint_diag(Ms, sweeps=100, thr=1e-12):
    """Cardoso-Souloumiac complex Jacobi joint diagonalisation; returns unitary V."""
    K = Ms[0].shape[0]; A = np.hstack(Ms).astype(complex); nm = len(Ms)
    V = np.eye(K, dtype=complex)
    for _ in range(sweeps):
        moved = False
        for p in range(K - 1):
            for q in range(p + 1, K):
                ip = np.arange(p, K * nm, K); iq = np.arange(q, K * nm, K)
                g = np.vstack([A[p, ip] - A[q, iq], A[p, iq] + A[q, ip], 1j * (A[q, ip] - A[p, iq])])
                w, vv = np.linalg.eigh(np.real(g @ g.conj().T))
                ang = vv[:, -1]
                if ang[0] < 0:
                    ang = -ang
                c = np.sqrt(0.5 + ang[0] / 2); s = 0.5 * (ang[1] - 1j * ang[2]) / c
                if abs(s) > thr:
                    moved = True
                    Gr = np.array([[c, -np.conj(s)], [s, c]])
                    pair = [p, q]
                    # rotate columns p,q of every matrix
                    for t in range(nm):
                        cols = [t * K + p, t * K + q]
                        A[:, cols] = A[:, cols] @ Gr
                    A[pair, :] = Gr.conj().T @ A[pair, :]
                    V[:, pair] = V[:, pair] @ Gr
        if not moved:
            break
    return V

def sobi(X, K, lags=(1, 2, 3, 4, 5)):
    """noise-corrected whitening + JD of Hermitian lag matrices; returns Yhat (N x K) = U_s (L_s - s2 I)^{1/2} V."""
    N, T = X.shape
    R0 = X @ X.conj().T / T
    lam, U = np.linalg.eigh(R0); lam = lam[::-1]; U = U[:, ::-1]
    s2h = lam[K:].mean(); Us = U[:, :K]; Ls = lam[:K]
    Bw = np.diag(1 / np.sqrt(Ls - s2h)) @ Us.conj().T
    Z = Bw @ X
    Ms = []
    for tau in lags:
        R = Z[:, tau:] @ Z[:, :-tau].conj().T / (T - tau)
        Ms.append((R + R.conj().T) / 2)
    V = joint_diag(Ms)
    return Us @ np.diag(np.sqrt(Ls - s2h)) @ V, s2h

def match(Yhat, Y):
    """permutation by maximal normalised correlation; returns columns aligned to Y (scale/phase arbitrary)."""
    K = Y.shape[1]; C = np.abs(Yhat.conj().T @ Y) / np.linalg.norm(Yhat, axis=0)[:, None]
    perm = [None] * K; used = set()
    for k in np.argsort(-C.max(axis=0)):
        j = max([j for j in range(K) if j not in used], key=lambda j: C[j, k])
        perm[k] = j; used.add(j)
    return Yhat[:, perm]

# ----------------------------------------------------------------- Newton-corrected lobe iteration
def jacobi_map_with_amp(th, y, Pi, ell):
    """Jacobi map F(th) and the subarray-1 amplitude estimates mu_1 (used for the closed-form Jacobian)."""
    N = y.size; Ns = N - ell
    z1 = Pi @ y[:Ns]; z2 = Pi @ y[ell:ell + Ns]
    A = steer(Ns, th); G = A.conj().T @ (Pi @ A)
    m1 = np.linalg.solve(G, A.conj().T @ z1); m2 = np.linalg.solve(G, A.conj().T @ z2)
    u0 = np.sin(th)
    u = u0 + wrap(np.angle(m2 * np.conj(m1)) - np.pi * ell * u0) / (np.pi * ell)
    return np.arcsin(np.clip(u, -1, 1)), m1

def run_lobe_newton(th0, y, Pi, ell, tol=1e-9, maxit=50, max_du=None):
    """theta <- theta + (I - J_hat)^{-1} (F(theta) - theta), J_hat = closed-form Jacobian at (theta, mu_1)."""
    th = np.array(th0, float); m = th.size; hist = [th.copy()]
    max_du = 0.5 / ell if max_du is None else max_du
    for it in range(1, maxit + 1):
        F, m1 = jacobi_map_with_amp(th, y, Pi, ell)
        r = F - th
        if m > 1:
            Jh = jacobian_cf(th, m1, Pi, ell)
            try:
                step = np.linalg.solve(np.eye(m) - Jh, r)
            except np.linalg.LinAlgError:
                step = r
        else:
            step = r
        du = np.sin(th + step) - np.sin(th)
        if np.max(np.abs(du)) > max_du:               # trust region in u (keeps the phase unwrapping valid)
            step = step * max_du / np.max(np.abs(du))
        th = th + step; hist.append(th.copy())
        if np.max(np.abs(step)) < tol:
            return th, it, np.array(hist), True
    return th, maxit, np.array(hist), False

# ----------------------------------------------------------------- multi-start near-lobe solver with residual selection
def lobe_residual(y, t_lobe, th_other, Yo):
    """full-array projected residual of the group model (used to rank starts; the error test of the branch)."""
    N = y.size
    Q = np.hstack([steer(N, t_lobe), steer(N, th_other)] + ([Yo] if Yo is not None and Yo.size else []))
    return np.linalg.norm(Pperp(Q) @ y) ** 2

def near_lobe_multistart(y, Pi, ell, uc, upeaks, th_other, Yo, N, region=None, tol=1e-10, maxit=50, extra=()):
    """starts: unresolved-peak splits +-0.5/N, +-1/N, and the two strongest peaks inside the lobe region."""
    region = 3.0 / N if region is None else region
    starts = [np.arcsin(np.clip(uc + np.array([-d, d]), -1, 1)) for d in (0.25 / N, 0.5 / N, 1.0 / N, 1.5 / N)]
    inl = upeaks[np.abs(upeaks - uc) < region]
    if inl.size >= 2:
        starts.append(np.arcsin(np.sort(inl[:2])))
    starts = list(extra) + starts
    best = None
    for s in starts:
        t, it, _, ok = run_lobe_newton(s, y, Pi, ell, tol=tol, maxit=maxit, max_du=1.0 / N)
        if not ok or np.any(np.abs(np.sin(t) - uc) > region):
            continue
        r = lobe_residual(y, t, th_other, Yo)
        if best is None or r < best[0]:
            best = (r, np.sort(t), it)
    return best

def Pi_band(Ns, centers, deltas, tau=1e-3):
    """fast-variant window operator: exact projector onto the complement of the band subspaces
    {eigenvectors of a_s(c) a_s(c)^H o S(delta) with eigenvalue > tau * max} of every nulled direction
    (DPSS-type band nulls; avoids tuning a loading, lesson 16 of the project)."""
    m = np.arange(Ns); B = []
    for c, d in zip(np.atleast_1d(centers), np.atleast_1d(deltas)):
        a = steer(Ns, c)
        R = (a @ a.conj().T) * np.sinc(d * (m[:, None] - m[None, :]))
        w, V = np.linalg.eigh(R)
        B.append(V[:, w > tau * w.max()])
    return Pperp(np.hstack(B)) if B else np.eye(Ns, dtype=complex)
