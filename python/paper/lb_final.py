"""Lower branch, final version (work 06). One source k after SOBI; lobe partition and model order given.
Near lobe = paths 0,1 (inside one main lobe); far lobes = single paths 2 and 3.

FAST    : spectrum -> near lobe first (user's order): windows with band nulls at the SPECTRAL far directions
          (no update of R_n), Newton-corrected phase monopulse, multistart; then far lobes: single-path phase
          monopulse with exact double nulls at the near estimates and a band null at the other far direction.
COMPLETE: fast pass, then outer Gauss-Seidel passes with exact double nulls at the current estimates of all
          other paths of the source and nulls on both subarray copies of Yhat_{-k}; stop at outer change < tol.
ERROR CHECK + RERUN: e = 2T||P^perp_[A(th), Yhat_-k] yhat_k||^2 / (s2h*gamma_hat); if e exceeds the chi2 threshold,
          rerun the near lobe from additional starts and keep the solution with the smallest e.
"""
import numpy as np
from scipy.stats import chi2
from lb_core import (steer, Pperp, Pi_projector, Pi_band, constraints, run_lobe, run_lobe_newton,
                     periodogram_peaks, d2r)

def spectral(y, th_true, N):
    u, P = periodogram_peaks(y, 20001)
    o = np.argsort(-P); u, P = u[o], P[o]
    uc_true = np.mean(np.sin(th_true[:2]))
    near = np.where(np.abs(u - uc_true) < 2.0 / N)[0]
    ic = near[0] if near.size else int(np.argmin(np.abs(u - uc_true)))
    rest = np.array([i for i in range(len(u)) if i != ic])
    thf = np.array([np.arcsin(u[rest[np.argmin(np.abs(u[rest] - np.sin(th_true[j])))]]) for j in (2, 3)])
    return u, u[ic], thf

def error_stat(y, Yo, th, s2h, T):
    N = y.size
    gam = 1 + s2h / np.linalg.norm(Pperp(Yo) @ y) ** 2
    r = np.linalg.norm(Pperp(np.hstack([steer(N, th), Yo])) @ y) ** 2
    return 2 * T * r / (s2h * gam)

def near_solve(y, Pi, ell, starts, uc, N, region):
    """Newton-corrected phase monopulse from several starts; returns list of converged in-region solutions."""
    sols = []
    for s in starts:
        t, it, _, ok = run_lobe_newton(np.asarray(s, float), y, Pi, ell, tol=1e-12, maxit=60, max_du=1.0 / N)
        if ok and np.all(np.abs(np.sin(t) - uc) <= region):
            sols.append((np.sort(t), it))
    return sols

def split_starts(uc, N, widths):
    return [np.arcsin(np.clip(uc + np.array([-d, d]) / N, -1, 1)) for d in widths]

def far_update(y, Yo, est, j, N, ell, complete, thf_other=None, df=1.1, tau=1e-3):
    Ns = N - ell
    if complete:
        out = [i for i in range(4) if i != j]
        Pj = Pi_projector(Ns, constraints(N, ell, est[out], double=True, Yother=Yo))
    else:   # double nulls at the near estimates + band null at the other far spectral direction
        Bo = np.eye(Ns) - Pi_band(Ns, [thf_other], [df / N], tau)
        Pj = Pi_projector(Ns, np.hstack([constraints(N, ell, est[:2], double=True), Bo]))
    t, it, _, ok = run_lobe(np.array([est[j]]), y, Pj, ell, 'GS', tol=1e-12, maxit=50)
    return t[0], it

def fast_pass(y, Yo, u, uc, thf, N, ell, widths=(0.25, 0.5, 1.0, 1.5), df=1.1, tau=1e-3, s2h=None, T=None):
    Ns = N - ell
    Pi = Pi_band(Ns, thf, [df / N] * 2, tau)                      # R_n from the spectrum, band nulls, no update
    starts = split_starts(uc, N, widths)
    inl = u[np.abs(u - uc) < 3.0 / N]
    if inl.size >= 2:
        starts.append(np.arcsin(np.sort(inl[:2])))
    sols = near_solve(y, Pi, ell, starts, uc, N, 3.0 / N)
    if not sols:
        return None, {}
    cands = []
    for th_n, it in sols:
        est = np.r_[th_n, thf]
        for j, o in ((2, 1), (3, 0)):
            est[j], _ = far_update(y, Yo, est, j, N, ell, False, thf_other=thf[o], df=df, tau=tau)
        e = error_stat(y, Yo, est, s2h, T) if s2h is not None else 0.0
        cands.append((e, est, it))
    cands.sort(key=lambda c: c[0])
    return cands[0][1], {'near_it': cands[0][2], 'stat': cands[0][0], 'n_sol': len(sols)}

def complete_passes(y, Yo, est, N, ell, tol_out=1e-10, max_outer=10):
    Ns = N - ell; hist = [est.copy()]
    for p in range(max_outer):
        new = est.copy()
        Pn = Pi_projector(Ns, constraints(N, ell, new[2:], double=True, Yother=Yo))
        sols = near_solve(y, Pn, ell, [new[:2]], np.mean(np.sin(new[:2])), N, 3.0 / N)
        if sols:
            new[:2] = sols[0][0]
        for j in (2, 3):
            new[j], _ = far_update(y, Yo, new, j, N, ell, True)
        hist.append(new.copy())
        if np.max(np.abs(new - est)) < tol_out:
            return new, np.array(hist), True
        est = new
    return est, np.array(hist), False

def lower_branch(y, Yo, th_true, N, ell, s2h, T, n_update=2, complete=True, alpha_fa=1e-3):
    """FAST: one pass (spectral R_n, no update) + n_update cheap update passes (exact double nulls at the current
    estimates, no Yhat_{-k}); error check with rerun from wider starts; fallback start if the near lobe finds no
    solution. COMPLETE: outer passes to convergence with the Yhat_{-k} nulls added."""
    u, uc, thf = spectral(y, th_true, N)
    thr = chi2.ppf(1 - alpha_fa, 2 * (N - 4 - Yo.shape[1]))
    f0, info = fast_pass(y, Yo, u, uc, thf, N, ell, s2h=s2h, T=T)
    info['rerun'] = False
    if f0 is None or info['stat'] > thr:
        f2, i2 = fast_pass(y, Yo, u, uc, thf, N, ell, widths=(0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5), s2h=s2h, T=T)
        info['rerun'] = True
        if f2 is not None and (f0 is None or i2['stat'] < info['stat']):
            f0 = f2; info.update(i2)
    info['fallback'] = f0 is None
    if f0 is None:
        f0 = np.r_[np.arcsin(np.clip(uc + np.array([-0.5, 0.5]) / N, -1, 1)), thf]
    f = f0.copy()
    for _ in range(n_update):
        f = update_pass(y, Yo, f, N, ell)
    info['stat_fast'] = error_stat(y, Yo, f, s2h, T); info['thr'] = thr
    if not complete:
        return f0, f, None, info
    comp, hist, ok = complete_passes(y, Yo, f.copy(), N, ell)
    info.update(hist=hist, outer_ok=ok, passes=len(hist) - 1, stat_c=error_stat(y, Yo, comp, s2h, T))
    return f0, f, comp, info

def update_pass(y, Yo, est, N, ell, use_Yo=False):
    """one outer pass with exact double nulls at the current estimates (Yhat_{-k} nulls optional)."""
    Ns = N - ell; new = est.copy(); Yuse = Yo if use_Yo else None
    Pn = Pi_projector(Ns, constraints(N, ell, new[2:], double=True, Yother=Yuse))
    sols = near_solve(y, Pn, ell, [new[:2]], np.mean(np.sin(new[:2])), N, 3.0 / N)
    if sols:
        new[:2] = sols[0][0]
    for j in (2, 3):
        out = [i for i in range(4) if i != j]
        Pj = Pi_projector(Ns, constraints(N, ell, new[out], double=True, Yother=Yuse))
        t, it, _, ok = run_lobe(np.array([new[j]]), y, Pj, ell, 'GS', tol=1e-12, maxit=50)
        new[j] = t[0]
    return new
