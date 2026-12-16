"""Numerical check of Theorem 2 (spectral projection characterisation of J_r(L)) on a small array (N=6)."""
import numpy as np
from core import *
np.set_printoptions(precision=6, suppress=True, linewidth=160)

def herm_basis(N):
    B = []
    for i in range(N):
        E = np.zeros((N, N), complex); E[i, i] = 1; B.append(E)
    for i in range(N):
        for j in range(i+1, N):
            E = np.zeros((N, N), complex); E[i, j] = E[j, i] = 1; B.append(E)
            E = np.zeros((N, N), complex); E[i, j] = 1j; E[j, i] = -1j; B.append(E)
    return np.array(B)

def J_r_spectral(m, L, ngrid=4096):
    """J_r(L) = Gram of projections of Phi_p = S^-1/2 dS_p S^-1/2 onto {S^1/2 Q S^1/2 : Q Hermitian trig. poly of degree L}"""
    N = m.N; w = 2*np.pi*(np.arange(ngrid)+0.5)/ngrid
    f, df = m.spec(w); Y = m.Y
    S = np.einsum('nk,kw,mk->wnm', Y, f, Y.conj())+m.sigma2*np.eye(N)[None]
    A = np.einsum('pnk,kw,mk->pwnm', m.dY, f, Y.conj()); dS = A+np.conj(np.transpose(A, (0, 1, 3, 2)))
    dS[m.idx_sig] += np.eye(N)[None]
    for k, p in enumerate(m.idx_rho): dS[p] += df[k][:, None, None]*np.outer(Y[:, k], Y[:, k].conj())[None]
    Hb = herm_basis(N)
    # basis functions Q_b(w): H cos(w tau) (tau=0..L), H sin(w tau) (tau=1..L)
    trig = [np.cos(0*w)]+[f_(t*w) for t in range(1, L+1) for f_ in (np.cos, np.sin)]
    nb = len(Hb)*len(trig)
    # Gram M_bb' = mean_w tr(Q_b S Q_b' S),  c_bp = mean_w tr(Q_b dS_p)
    HS = np.einsum('hab,wbc->hwac', Hb, S)                       # H_h S(w)
    G0 = np.einsum('hwab,gwba->hgw', HS, HS).real                # tr(H_h S H_g S)
    M = np.zeros((nb, nb)); c = np.zeros((nb, m.npar))
    tr_dS = np.einsum('hab,pwba->hpw', Hb, dS).real              # tr(H_h dS_p)
    for i, ti in enumerate(trig):
        c[i*len(Hb):(i+1)*len(Hb)] = (tr_dS*ti[None, None, :]).mean(-1)
        for j, tj in enumerate(trig):
            M[i*len(Hb):(i+1)*len(Hb), j*len(Hb):(j+1)*len(Hb)] = (G0*(ti*tj)[None, None, :]).mean(-1)
    return c.T@np.linalg.solve(M, c)

if __name__ == '__main__':
    m = Model(N=6, centers=(-20, 20), offs=(-3, 4), snr_db=0, rho_unknown=True)
    JX = J_full(m, ngrid=4096)
    print('N=6, K=2, M=2, SNR=0 dB, rho unknown')
    for L in (0, 1, 2, 3, 4):
        Om, D, sel = stats_setup(m, L)
        Jb = info(D, Om)
        Js = J_r_spectral(m, L)
        rel = np.abs(Jb-Js).max()/np.abs(Jb).max()
        gap = np.linalg.eigvalsh(JX-Js)
        tr_gap = np.trace(np.linalg.solve(JX, JX-Js))
        print(f'L={L}: ||J_r(Bartlett)-J_r(spectral projection)||/||J|| = {rel:.1e}; eig(J_X-J_r) min {gap.min()/np.abs(JX).max():+.1e} max {gap.max()/np.abs(JX).max():.2e}; tr(J_X^-1 (J_X-J_r)) = {tr_gap:.3e}')
