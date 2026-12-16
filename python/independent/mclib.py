
import numpy as np, time
import doalib as dl

def unstruct_sd(N, groups, s2, rhos):
    """unstructured SML sandwich (equilibrated inversion), angle std per sample, group-sorted order."""
    th = np.concatenate([g[0] for g in groups]); A = dl.steer(N, th); dA = dl.dsteer(N, th); D = th.size
    P = np.zeros((D, D), complex); o = 0
    for t, a in groups:
        M = t.size; P[o:o+M, o:o+M] = np.outer(a, a.conj()); o += M
    PAH = P@A.conj().T; mats = []
    for i in range(D):
        M = np.outer(dA[:, i], PAH[i]); mats.append(M+M.conj().T)
    for i in range(D): mats.append(np.outer(A[:, i], A[:, i].conj()))
    for i in range(D):
        for j in range(i+1, D):
            M = np.outer(A[:, i], A[:, j].conj()); mats.append(M+M.conj().T); mats.append(1j*M-1j*M.conj().T)
    mats.append(np.eye(N, dtype=complex)); dR = np.array(mats)
    R = A@P@A.conj().T+s2*np.eye(N); V = np.column_stack([dl.steer(N, t)@a for t, a in groups])
    Ri = np.linalg.inv(R); X = np.einsum('ij,pjk->pik', Ri, dR)
    F = np.real(np.einsum('pij,qji->pq', X, X)); B = np.einsum('pij,jk->pik', X, Ri); Om = F.copy(); K = V.shape[1]
    for k in range(K):
        for l in range(K):
            r = rhos[k]*rhos[l]
            if r == 0: continue
            a = np.einsum('i,pij,j->p', V[:, l].conj(), B, V[:, k]); b = np.einsum('i,pij,j->p', V[:, k].conj(), B, V[:, l])
            Om += 2*r/(1-r)*np.real(np.outer(a, b))
    d = 1/np.sqrt(np.diag(F)); Fti = np.linalg.inv(F*d[:, None]*d[None, :]); S = d[:, None]*(Fti@(Om*d[:, None]*d[None, :])@Fti)*d[None, :]
    v = np.diag(S)[:D]; out = []; o = 0
    for t, _ in groups:
        out.append(v[o:o+t.size][np.argsort(t)]); o += t.size
    return np.concatenate(out)

def run_mc(groups, rhos, snr, T, nrun, seed, kind='gauss', methods=('alg1', 'mode', 'ms', 'sml'), nGN=3, N=16):
    Ms = [g[0].size for g in groups]; m = dl.Model(N, Ms); D = m.D; K = m.K
    ths = [g[0] for g in groups]; als = [g[1] for g in groups]; s2 = 10**(-snr/10)
    eta0 = m.pack(ths, als, s2); Y = m.V(eta0)
    S, _ = dl.theory_struct(m, eta0, rhos); sd_s = np.sqrt(dl.sorted_diag(m, S, ths)/T)
    try: sd_u = np.sqrt(unstruct_sd(N, groups, s2, rhos)/T)
    except Exception: sd_u = np.full(D, np.nan)
    rng = np.random.default_rng(seed); out = {k: [] for k in ('alg1_start', 'alg1', 'alg1_dl', 'alg1_lam', 'mode', 'ms', 'ms_dl', 'sml', 't_alg1', 't_mode', 't_ms')}
    for r in range(nrun):
        X = dl.gen_data(rng, Y, rhos, s2, T, kind=kind)
        Rh = X@X.conj().T/T
        hs, _, _ = dl.scoring(m, eta0, Rh, maxit=30); Ls = m.loglik(hs, Rh); out['sml'].append(dl.group_err(m, hs, ths))
        if 'alg1' in methods:
            t0 = time.perf_counter()
            Yh, s2h, R0 = dl.amuse(X, K); e = dl.alg1_start(m, Yh, s2h, nGN); e1, _, lam = dl.scoring(m, e, R0, maxit=1)
            out['t_alg1'].append(time.perf_counter()-t0)
            out['alg1_start'].append(dl.group_err(m, e, ths)); out['alg1'].append(dl.group_err(m, e1, ths))
            out['alg1_dl'].append(T*(m.loglik(e1, Rh)-Ls)); out['alg1_lam'].append(lam)
        if 'mode' in methods or 'ms' in methods:
            t0 = time.perf_counter()
            R0m = X@X.conj().T/T; thm, s2m, Es, ls = dl.mode_doa(R0m, D, K)
            out['t_mode'].append(time.perf_counter()-t0); out['mode'].append(dl.flat_err(thm, ths))
            if 'ms' in methods:
                t0 = time.perf_counter()
                em = dl.mode_start(m, thm, Es, ls, s2m); em1, _, _ = dl.scoring(m, em, R0m, maxit=1)
                out['t_ms'].append(time.perf_counter()-t0+out['t_mode'][-1])
                out['ms'].append(dl.group_err(m, em1, ths)); out['ms_dl'].append(T*(m.loglik(em1, Rh)-Ls))
    res = {k: np.array(v) for k, v in out.items() if len(v)}
    res.update(sd_s=sd_s, sd_u=sd_u, snr=snr, T=T, rhos=np.array(rhos, float))
    return res

def summarize(res, key, ref='s', fail_dl=-10.0, z_out=10.0):
    """fraction of failures (likelihood rule for structured outputs, 10-sigma rule otherwise) and mean-over-angles dB of MSE/sd_s^2 over the rest."""
    e = res[key]; sd = res['sd_s'] if ref == 's' else res['sd_u']
    if key+'_dl' in res: bad = res[key+'_dl'] < fail_dl
    else: bad = np.max(np.abs(e)/sd, 1) > z_out
    if (~bad).sum() < 3: return float(bad.mean()), np.nan
    return float(bad.mean()), float(np.mean(10*np.log10(np.mean(e[~bad]**2, 0)/res['sd_s']**2)))
