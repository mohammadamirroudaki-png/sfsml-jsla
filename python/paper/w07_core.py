"""Work 07: joint SML scoring ("SML-monopulse") after the lower-branch start.
eta = [theta (D) | per group: Re a_k1, (Re,Im) a_k2..a_kM | s2]   (phase reference: Im a_k1 = 0)
R(eta) = V V^H + s2 I,  v_k = A(theta_k) alpha_k   (unit-power sources; power absorbed in alpha).
iid-SML criterion per sample: l = -log det R - tr(R^{-1} Rhat).
score s_p = tr(R^{-1} dR_p R^{-1} (Rhat - R)) = 2 Re{ (R^{-1} dv_p)^H (Rhat - R) (R^{-1} v_k) }   (beam form)
Fisher (iid) F_pq = tr(R^{-1} dR_p R^{-1} dR_q).
"""
import numpy as np
from lb_core import steer, dsteer

class Model:
    def __init__(self, N, Ms):
        self.N = N; self.Ms = list(Ms); self.K = len(Ms); self.D = sum(Ms)
        self.ith = []; o = 0
        for m in Ms: self.ith.append(np.arange(o, o + m)); o += m
        self.ial = []
        for m in Ms: self.ial.append(np.arange(o, o + 2 * m - 1)); o += 2 * m - 1
        self.is2 = o; self.p = o + 1

    def pack(self, ths, als, s2):
        eta = np.zeros(self.p)
        for k in range(self.K):
            a = als[k] * np.exp(-1j * np.angle(als[k][0]))          # phase reference
            eta[self.ith[k]] = ths[k]
            eta[self.ial[k]] = np.r_[a[0].real, np.ravel(np.column_stack([a[1:].real, a[1:].imag]))]
        eta[self.is2] = s2
        return eta

    def unpack(self, eta):
        ths, als = [], []
        for k in range(self.K):
            ths.append(eta[self.ith[k]].copy()); r = eta[self.ial[k]]
            als.append(np.r_[r[0], r[1::2] + 1j * r[2::2]])
        return ths, als, eta[self.is2]

    def V(self, eta):
        ths, als, _ = self.unpack(eta)
        return np.column_stack([steer(self.N, t) @ a for t, a in zip(ths, als)])

    def dV(self, eta):
        """list over parameters (excluding s2) of (k, dv) with dv = d v_k / d eta_p."""
        ths, als, _ = self.unpack(eta); out = [None] * (self.p - 1)
        for k in range(self.K):
            A = steer(self.N, ths[k]); dA = dsteer(self.N, ths[k])
            for i, ip in enumerate(self.ith[k]): out[ip] = (k, als[k][i] * dA[:, i])
            idx = self.ial[k]; out[idx[0]] = (k, A[:, 0].astype(complex))
            for i in range(1, self.Ms[k]):
                out[idx[2 * i - 1]] = (k, A[:, i].astype(complex)); out[idx[2 * i]] = (k, 1j * A[:, i])
        return out

    def R(self, eta):
        V = self.V(eta); return V @ V.conj().T + eta[self.is2] * np.eye(self.N)

    def dR(self, eta):
        V = self.V(eta); out = []
        for k, dv in self.dV(eta):
            M = np.outer(dv, V[:, k].conj()); out.append(M + M.conj().T)
        out.append(np.eye(self.N, dtype=complex)); return out

    def loglik(self, eta, Rh):
        # Cholesky-based; numerically indefinite or ill-conditioned R (coincident paths with
        # exploding gains) is rejected (bug fix, turn 11)
        if eta[self.is2] <= 0: return -np.inf
        R = self.R(eta)
        try: L = np.linalg.cholesky(R)
        except np.linalg.LinAlgError: return -np.inf
        d = np.real(np.diag(L))
        if d.min() <= 0 or d.max() / d.min() > 1e6: return -np.inf
        Z = np.linalg.solve(L, Rh); W = np.linalg.solve(L, Z.conj().T)
        return -2 * np.sum(np.log(d)) - np.real(np.trace(W))

    def score_fisher(self, eta, Rh):
        R = self.R(eta); Ri = np.linalg.inv(R); dRs = self.dR(eta)
        E = Ri @ (Rh - R) @ Ri
        B = [Ri @ d for d in dRs]
        s = np.array([np.real(np.sum(d.T * E)) for d in dRs])         # tr(dR_p E)
        F = np.array([[np.real(np.sum(Bp.T * Bq)) for Bq in B] for Bp in B])   # tr(Ri dRp Ri dRq)
        return s, F

    def score_beams(self, eta, Rh):
        """same score, written as adaptive sum/difference beams (monopulse form) -- for the identity check."""
        R = self.R(eta); Ri = np.linalg.inv(R); V = self.V(eta); s = np.zeros(self.p)
        W = Ri @ V                                                     # sum beams R^{-1} v_k
        for p, (k, dv) in enumerate(self.dV(eta)):
            d = Ri @ dv                                                # difference beam R^{-1} dv_p
            s[p] = 2 * np.real(d.conj() @ (Rh - R) @ W[:, k])
        s[self.is2] = np.real(np.trace(Ri @ (Rh - R) @ Ri))
        return s

def scoring(model, eta0, Rh, maxit=30, tol=1e-10, record=(1, 2, 3)):
    """Fisher scoring with backtracking on the iid-SML likelihood. Returns final eta, iterates at 'record', #its."""
    eta = eta0.copy(); L = model.loglik(eta, Rh); rec = {}
    for it in range(1, maxit + 1):
        s, F = model.score_fisher(eta, Rh)
        step = np.linalg.solve(F, s); t = 1.0; ok = False
        while t > 1e-4:
            cand = eta + t * step
            Lc = model.loglik(cand, Rh)
            if np.isfinite(Lc) and Lc >= L - 1e-12 * abs(L):
                ok = True; break
            t /= 2
        if not ok:                         # backtracking failed: stay at the current point (bug fix, turn 9)
            for r in record:
                if r not in rec: rec[r] = eta.copy()
            return eta, rec, it
        eta = cand; L = Lc
        if it in record: rec[it] = eta.copy()
        if np.max(np.abs(t * step[:model.D])) < tol:
            for r in record:
                if r > it: rec[r] = eta.copy()
            return eta, rec, it
    for r in record:
        if r not in rec: rec[r] = eta.copy()
    return eta, rec, maxit

# ---------------------------------------------------------------- theory
def sandwich_iid(model, eta, rhos):
    """asymptotic covariance (x T) of iid-SML for AR(1) sources with real rho: F^{-1} Omega F^{-1}."""
    R = model.R(eta); Ri = np.linalg.inv(R); V = model.V(eta); dRs = model.dR(eta)
    B = [Ri @ d @ Ri for d in dRs]
    F = np.array([[np.real(np.trace(Ri @ dp @ Ri @ dq)) for dq in dRs] for dp in dRs])
    Om = F.copy()
    for k in range(model.K):
        for l in range(model.K):
            r = rhos[k] * rhos[l]; c = 2 * r / (1 - r)
            if c == 0: continue
            a = np.array([V[:, l].conj() @ Bp @ V[:, k] for Bp in B])     # v_l^H B_p v_k
            b = np.array([V[:, k].conj() @ Bq @ V[:, l] for Bq in B])     # v_k^H B_q v_l
            Om += c * np.real(np.outer(a, b))
    Fi = np.linalg.inv(F)
    return Fi @ Om @ Fi, Fi

def crb_X(model, eta, rhos, nw=4096):
    """Whittle CRB (x T) for theta, with nuisance alpha, s2, rho (Schur complement). AR(1), real rho."""
    V = model.V(eta); N = model.N; K = model.K; s2 = eta[model.is2]
    dRs0 = []                                   # source-parameter derivatives of v_k v_k^H (unit spectrum)
    for k, dv in model.dV(eta):
        M = np.outer(dv, V[:, k].conj()); dRs0.append((k, M + M.conj().T))
    P = model.p + K; J = np.zeros((P, P))
    w = 2 * np.pi * (np.arange(nw) + 0.5) / nw - np.pi
    for om in w:
        f = np.array([(1 - r ** 2) / (1 - 2 * r * np.cos(om) + r ** 2) for r in rhos])
        df = np.array([(-2 * r * (1 - 2 * r * np.cos(om) + r ** 2) - (1 - r ** 2) * (2 * r - 2 * np.cos(om)))
                       / (1 - 2 * r * np.cos(om) + r ** 2) ** 2 for r in rhos])
        S = (V * f[None, :]) @ V.conj().T + s2 * np.eye(N); Si = np.linalg.inv(S)
        dS = [f[k] * M for k, M in dRs0] + [np.eye(N)] + [df[k] * np.outer(V[:, k], V[:, k].conj()) for k in range(K)]
        X = [Si @ d for d in dS]
        J += np.array([[np.real(np.sum(a.T * b)) for b in X] for a in X])
    J /= nw
    return np.linalg.inv(J)[:model.D, :model.D]
