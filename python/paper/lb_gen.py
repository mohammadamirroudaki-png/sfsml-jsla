"""Multi-subarray phase monopulse (N_B >= 2 subarrays, stride ell, length Ns). N_B = 2 is the two-subarray case.
mu_b = G^{-1} Psi^H J_b y,  b = 1..N_B ;  u_i <- u_i + sum_b w_b wrap(arg(mu_{b+1,i} mu_{b,i}^*) - pi ell u_i)/(pi ell)
Linearisation: kappa_b = w_{b-1} - w_b  (sum kappa = 0, sum kappa_b (b-1) = 1).
Weights: BLUE for a data-error covariance P, optionally annihilating the other SOBI vectors (leakage).
"""
import numpy as np
from lb_core import steer, dsteer, wrap, Pperp

def nb_of(N, Ns, ell):
    return (N - Ns) // ell + 1

def sel(N, Ns, ell, b):
    J = np.zeros((Ns, N)); J[:, b * ell:b * ell + Ns] = np.eye(Ns); return J

def mus(th, y, Pi, ell, Ns):
    N = y.size; NB = nb_of(N, Ns, ell)
    A = steer(Ns, th); G = A.conj().T @ Pi @ A
    Z = np.column_stack([Pi @ y[b * ell:b * ell + Ns] for b in range(NB)])
    return np.linalg.solve(G, A.conj().T @ Z), A, G            # m x NB

def R_rows(th, Pi, ell, Ns, N, i):
    """rows r_b = z_i^{-(b)} v_i^H J_b (b = 0..NB-1): first-order data functional of the phase of path i."""
    NB = nb_of(N, Ns, ell); A = steer(Ns, th); G = A.conj().T @ Pi @ A
    v = np.linalg.solve(G, A.conj().T @ Pi)[i]                  # v_i^H (Ns)
    z = np.exp(1j * np.pi * ell * np.sin(th[i]))
    R = np.zeros((NB, N), complex)
    for b in range(NB):
        R[b, b * ell:b * ell + Ns] = z ** (-b) * v
    return R

def blue_kappa(R, P, Nu=None, ridge=1e-12):
    """min kappa^T Re(R P R^H) kappa  s.t. sum kappa = 0, sum kappa_b b = 1 [, kappa^T R Nu = 0 (complex)]."""
    NB = R.shape[0]; Q = np.real(R @ P @ R.conj().T); Q = Q + ridge * np.trace(Q) / NB * np.eye(NB)
    C = [np.ones(NB), np.arange(NB, dtype=float)]; f = [0.0, 1.0]
    if Nu is not None:
        for col in (R @ Nu).T:
            C += [col.real, col.imag]; f += [0.0, 0.0]
    C = np.array(C).T; f = np.array(f)
    Qi_C = np.linalg.solve(Q, C)
    return Qi_C @ np.linalg.solve(C.T @ Qi_C, f)

def kappa_to_w(kap):
    return -np.cumsum(kap)[:-1]                                 # w_b, b = 1..NB-1 ; sum w = 1

def weights(th, Pi, ell, Ns, N, P, Nu=None):
    if nb_of(N, Ns, ell) == 2:
        return [np.array([1.0]) for _ in th]
    return [kappa_to_w(blue_kappa(R_rows(th, Pi, ell, Ns, N, i), P, Nu)) for i in range(th.size)]

def gmap(th, y, Pi, ell, Ns, W):
    """Jacobi map with per-path phase-difference weights W[i] (length NB-1)."""
    M, _, _ = mus(th, y, Pi, ell, Ns)
    u0 = np.sin(th); new = np.empty_like(th)
    for i in range(th.size):
        d = wrap(np.angle(M[i, 1:] * np.conj(M[i, :-1])) - np.pi * ell * u0[i])
        new[i] = np.arcsin(np.clip(u0[i] + W[i] @ d / (np.pi * ell), -1, 1))
    return new, M

def jac_cf(th, al, Pi, ell, Ns, W):
    """closed-form Jacobian: J_ii = 0, J_ij = -Im[g_i^(j) (al_j/al_i) sum_b kappa_b (z_j/z_i)^b]/(pi ell cos th_i)."""
    m = th.size; A = steer(Ns, th); dA = dsteer(Ns, th); G = A.conj().T @ Pi @ A
    u = np.sin(th); J = np.zeros((m, m))
    for i in range(m):
        w = W[i]; kap = np.r_[0, w] - np.r_[w, 0]; b = np.arange(kap.size)
        for j in range(m):
            if i == j: continue
            g = np.linalg.solve(G, A.conj().T @ Pi @ dA[:, j])
            s = kap @ np.exp(1j * np.pi * ell * (u[j] - u[i]) * b)
            J[i, j] = -np.imag(g[i] * (al[j] / al[i]) * s) / (np.pi * ell * np.cos(th[i]))
    return J

def Dfun(th, al, Pi, ell, Ns, N, W):
    """D (N x m): first-order angle error of the Jacobi map = Im(D^H e)."""
    D = np.zeros((N, th.size), complex)
    for i in range(th.size):
        w = W[i]; kap = np.r_[0, w] - np.r_[w, 0]
        R = R_rows(th, Pi, ell, Ns, N, i)
        D[:, i] = (kap @ R).conj() / np.conj(al[i] * np.pi * ell * np.cos(th[i]))
    return D

def cov(th, al, Pi, ell, Ns, N, W, Sig):
    J = jac_cf(th, al, Pi, ell, Ns, W); D = Dfun(th, al, Pi, ell, Ns, N, W)
    M = np.linalg.inv(np.eye(th.size) - J)
    return M @ (0.5 * np.real(D.conj().T @ Sig @ D)) @ M.T, J

def newton(th0, y, Pi, ell, Ns, P, Nu=None, tol=1e-12, maxit=60):
    th = np.array(th0, float); N = y.size
    for it in range(1, maxit + 1):
        W = weights(th, Pi, ell, Ns, N, P, Nu)
        F, M = gmap(th, y, Pi, ell, Ns, W)
        if th.size > 1:
            Jh = jac_cf(th, M[:, 0], Pi, ell, Ns, W)
            try: step = np.linalg.solve(np.eye(th.size) - Jh, F - th)
            except np.linalg.LinAlgError: step = F - th
        else:
            step = F - th
        du = np.sin(th + step) - np.sin(th)
        if np.max(np.abs(du)) > 1.0 / N: step *= (1.0 / N) / np.max(np.abs(du))
        th = th + step
        if np.max(np.abs(step)) < tol: return th, it, True
    return th, maxit, False

def cons(Ns, th_null, double=True):
    """window null constraints of length Ns (far/out-of-lobe paths only; leakage is handled by the weights)."""
    c = [steer(Ns, th_null)]
    if double:
        c.append(dsteer(Ns, th_null))
    return np.hstack(c)

def pdml_gn(y, Yo, th, steps=2):
    """Gauss-Newton steps on the full-array PDML criterion (Kaufman Jacobian, backtracking)."""
    N = y.size; th = np.array(th, float)
    V = lambda t: np.linalg.norm(Pperp(np.hstack([steer(N, t), Yo])) @ y) ** 2
    for _ in range(steps):
        A = steer(N, th); Q = np.hstack([A, Yo]); beta = np.linalg.lstsq(Q, y, rcond=None)[0][:th.size]
        P = Pperp(Q); r = P @ y; Jm = -(P @ (dsteer(N, th) * beta[None, :]))
        step = -np.linalg.lstsq(np.vstack([Jm.real, Jm.imag]), np.r_[r.real, r.imag], rcond=None)[0]
        V0 = np.linalg.norm(r) ** 2; t = 1.0
        while t > 1e-3 and V(th + t * step) > V0:
            t /= 2
        if V(th + t * step) <= V0:
            th = th + t * step
    return th

def multi_pass(y, est, N, Ns, ell, P):
    """one pass of the multi-subarray monopulse (BLUE weights, no leakage constraint), double nulls at est."""
    new = est.copy()
    Pi = np.eye(Ns) - 0 if False else None
    from lb_core import Pi_projector
    Pn = Pi_projector(Ns, cons(Ns, new[2:]))
    t, it, ok = newton(new[:2], y, Pn, ell, Ns, P)
    if ok: new[:2] = np.sort(t)
    for j in (2, 3):
        o = [i for i in range(4) if i != j]
        Pj = Pi_projector(Ns, cons(Ns, new[o]))
        t, it, ok = newton(new[j:j + 1], y, Pj, ell, Ns, P)
        if ok: new[j] = t[0]
    return new
