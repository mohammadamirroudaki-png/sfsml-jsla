
import numpy as np, itertools
import doalib as dl

def pdml_res(y, Yo, th):
    B = np.hstack([dl.steer(y.size, th), Yo]); beta = np.linalg.lstsq(B, y, rcond=None)[0]; r = y-B@beta
    return float(np.real(np.vdot(r, r)))

def capture_cands(y, Yo, M, L=3, ds=(0.3, 0.6), steps=8):
    """step (ii) of the chain: pencil start, split starts (+-d/N in sin theta), re-split close pairs,
    PDML Gauss-Newton from each; the L best distinct solutions by the PDML residual."""
    N = y.size; t0 = dl.mp(y, M); u0 = np.sin(t0)
    al = np.abs(np.linalg.lstsq(np.hstack([dl.steer(N, t0), Yo]), y, rcond=None)[0][:M])
    starts = [t0]
    if M >= 2:
        for i in range(M):
            j = [q for q in np.argsort(al) if q != i][0]; keep = [q for q in range(M) if q not in (i, j)]
            for d in ds: starts.append(np.arcsin(np.clip(np.r_[u0[keep], u0[i]-d/N, u0[i]+d/N], -1, 1)))
    for i in range(M):
        for j in range(i+1, M):
            if abs(u0[i]-u0[j]) < 1.5/N:
                uc = (u0[i]+u0[j])/2
                for d in ds:
                    u = u0.copy(); u[i] = uc-d/N; u[j] = uc+d/N; starts.append(np.arcsin(np.clip(u, -1, 1)))
    sols = []
    for s in starts:
        g = np.sort(np.arcsin(np.sin(dl.pdml_gn(y, Yo, s, steps))))
        if g.size > 1 and np.min(np.diff(np.sin(g))) < 0.05/N: continue
        if all(np.abs(g-q[1]).max() > 1e-3 for q in sols): sols.append((pdml_res(y, Yo, g), g))
    sols.sort(key=lambda q: q[0])
    return [q[1] for q in sols[:L]] or [np.sort(t0)]

def chain_select(m, Yh, s2h, Rh, cands, T, pre_steps=2, kappa=10.0):
    """step (iii): every combination of candidates, gains by projected least squares, two SML steps;
    keep the combination of the best candidates unless another raises 2T l_T by more than kappa."""
    res = []
    for combo in itertools.product(*[range(len(c)) for c in cands]):
        tt, aa = [], []
        for k, ci in enumerate(combo):
            g = cands[k][ci]; Yo = np.delete(Yh, k, axis=1)
            a = np.linalg.lstsq(np.hstack([dl.steer(m.N, g), Yo]), Yh[:, k], rcond=None)[0][:g.size]
            o = np.argsort(-np.abs(a)); tt.append(g[o]); aa.append(a[o])
        e, _, _ = dl.scoring(m, m.pack(tt, aa, s2h), Rh, maxit=pre_steps)
        res.append((m.loglik(e, Rh), e))
    Ld = res[0][0]; best = max(res, key=lambda q: q[0])
    return (best if 2*T*(best[0]-Ld) > kappa else res[0])[1]

def chain(m, X, T):
    Yh, s2h, R0 = dl.amuse(X, m.K)
    cands = [capture_cands(Yh[:, k], np.delete(Yh, k, axis=1), m.Ms[k]) for k in range(m.K)]
    return chain_select(m, Yh, s2h, R0, cands, T), R0
