"""Nuisance-ZF lobe map: the other SOBI vectors enter as extra columns/beams per subarray (no window nulls)."""
import numpy as np
from lb_core import steer, wrap, Pperp, Pi_projector, constraints, d2r, scenario, pdml_C, run_lobe

def nz_map(th, y, Pi, ell, Nu):
    N = y.size; Ns = N - ell; m = th.size
    A = steer(Ns, th); Bn = [Nu[:Ns, :], Nu[ell:ell + Ns, :]]
    Psi = Pi @ np.hstack([A, (Bn[0] + Bn[1]) / 2])          # m path windows + (K-1) nuisance windows
    mu = []
    for s, sl in enumerate((slice(0, Ns), slice(ell, ell + Ns))):
        G = Psi.conj().T @ np.hstack([A, Bn[s]])
        mu.append(np.linalg.solve(G, Psi.conj().T @ y[sl])[:m])
    u0 = np.sin(th)
    return np.arcsin(np.clip(u0 + wrap(np.angle(mu[1] * np.conj(mu[0])) - np.pi * ell * u0) / (np.pi * ell), -1, 1))

def nz_jac(th, y, Pi, ell, Nu, h=1e-7):
    m = th.size; J = np.zeros((m, m))
    for j in range(m):
        e = np.zeros(m); e[j] = h
        J[:, j] = (nz_map(th + e, y, Pi, ell, Nu) - nz_map(th - e, y, Pi, ell, Nu)) / (2 * h)
    return J

def nz_newton(th0, y, Pi, ell, Nu, tol=1e-12, maxit=60, max_du=None):
    th = np.array(th0, float); N = y.size; max_du = 1.0 / N if max_du is None else max_du
    for it in range(1, maxit + 1):
        r = nz_map(th, y, Pi, ell, Nu) - th
        J = nz_jac(th, y, Pi, ell, Nu)
        try:
            step = np.linalg.solve(np.eye(th.size) - J, r)
        except np.linalg.LinAlgError:
            step = r
        du = np.sin(th + step) - np.sin(th)
        if np.max(np.abs(du)) > max_du:
            step *= max_du / np.max(np.abs(du))
        th = th + step
        if np.max(np.abs(step)) < tol:
            return th, it, True
    return th, maxit, False

def nz_cov(th, y, Pi, ell, Nu, Sig):
    """first-order covariance of the converged estimate for a circular data error with covariance Sig."""
    N = y.size; m = th.size; J = nz_jac(th, y, Pi, ell, Nu); Fx = np.zeros((m, 2 * N)); h = 1e-7
    for q in range(2 * N):
        d = np.zeros(N, complex); d[q % N] = h * (1 if q < N else 1j)
        Fx[:, q] = (nz_map(th, y + d, Pi, ell, Nu) - nz_map(th, y - d, Pi, ell, Nu)) / (2 * h)
    Sr = 0.5 * np.block([[Sig.real, -Sig.imag], [Sig.imag, Sig.real]])
    M = np.linalg.inv(np.eye(m) - J)
    return M @ Fx @ Sr @ Fx.T @ M.T, J

if __name__ == '__main__':
    N = 16; groups = scenario(N); Y = np.column_stack([steer(N, th) @ al for th, al in groups]); PY = Pperp(Y)
    for k, (th, al) in enumerate(groups):
        Yo = np.delete(Y, k, axis=1); y = Y[:, k]; Ck, g = pdml_C(N, th, al, Yo, 1.0); Hi = Ck / (g / 2)
        for ell in (2, 3, 4):
            Ns = N - ell
            Pi = Pi_projector(Ns, constraints(N, ell, th[2:], double=True))
            S, J = nz_cov(th[:2], y, Pi, ell, Yo, PY)
            eta = list(np.diag(S) / (0.5 * np.diag(Hi)[:2]))
            fp = np.abs(nz_map(th[:2], y, Pi, ell, Yo) - th[:2]).max()
            for j in (2, 3):
                o = [i for i in range(4) if i != j]
                Pj = Pi_projector(Ns, constraints(N, ell, th[o], double=True))
                Sj, Jj = nz_cov(th[j:j + 1], y, Pj, ell, Yo, PY); eta.append(Sj[0, 0] / (0.5 * Hi[j, j]))
            print('g%d ell=%d: fixed-pt err %.1e | J diag %s offd %s | eta vs PDML (dB) %s' % (
                k + 1, ell, fp, np.round(np.diag(J), 3), np.round([J[0, 1], J[1, 0]], 3), np.round(10 * np.log10(eta), 2)))
