"""One joint Gauss-Newton step (on the SOBI-output minimum-distance criterion) started from the per-group projected-NLS
estimates: does it recover CRB_SOBI (~CRB_X)?  (candidate claim of the brief, item 8, in its SOBI-output version)"""
import numpy as np, time
from estimators import *
def init_from_groups(fit, Yh, s2, th):
    m = fit.m; p = fit.phi0[:fit.np_].copy()
    for k in range(m.K):
        A = fit.steer(th[k*m.M:(k+1)*m.M]); b = np.linalg.lstsq(A, Yh[:, k], rcond=None)[0]
        al = b/b[0]; Pk = abs(b[0])**2
        cols = m.group_cols(k); p[cols[:m.M]] = th[k*m.M:(k+1)*m.M]
        vals = []
        for i in range(1, m.M): vals += [al[i].real, al[i].imag]
        p[cols[m.M:-1]] = vals; p[cols[-1]] = Pk
    p[-1] = s2
    return p
def gn_step(fit, w_hat, p0, h=1e-7):
    r0 = fit.Wh@(w_hat-fit.omega_model(p0))
    J = np.array([(fit.Wh@(fit.omega_model(p0+h*e)-fit.omega_model(p0-h*e)))/(2*h) for e in np.eye(len(p0))]).T
    d = np.linalg.lstsq(J, r0, rcond=None)[0]
    m = fit.m; iP = [m.group_cols(k)[-1] for k in range(m.K)]+[len(p0)-1]
    c0 = r0@r0; t = 1.0
    for _ in range(20):                       # safeguarded (step-halving) Gauss-Newton step
        p1 = p0+t*d
        if np.all(p1[iP] > 0):
            r1 = fit.Wh@(w_hat-fit.omega_model(p1))
            if r1@r1 <= c0: return p1
        t /= 2
    return p0
if __name__ == '__main__':
    import sys
    for snr, trials in (((10, 400), (20, 300), (0, 300)) if len(sys.argv) < 2 else ((int(sys.argv[1]), 300),)):
        m = Model(centers=(-3, 3), snr_db=snr); T = 1000
        s1 = sobi_info(m, 1); fit = Fitter(m, s1['Sw'])
        cX = theta_crb_diag(J_full(m), 8)/T; cO = theta_crb_diag(s1['Jo'], 8, drop=m.idx_rho)/T
        rng = np.random.default_rng(99+snr); E0 = []; E1 = []; E2 = []; t0 = time.time()
        for i in range(trials):
            x = gen_data(m, T, rng); Yh, s2 = sobi(*sample_covs(x, 1)); w = omega_vec(Yh, s2)
            th = np.concatenate([fit.group_nls(Yh, k, True) for k in range(m.K)])
            p0 = init_from_groups(fit, Yh, s2, th); p1 = gn_step(fit, w, p0); p2 = gn_step(fit, w, p1)
            E0.append(th-m.ang.ravel()); E1.append(p1[:8]-m.ang.ravel()); E2.append(p2[:8]-m.ang.ravel())
        f = lambda E: np.mean(10*np.log10((np.array(E)**2).mean(0)/cX))
        print(f'SNR={snr} dB T={T} trials={trials} ({time.time()-t0:.0f}s): mean 10log10(MSE/CRB_X): per-group projected NLS {f(E0):.2f} dB -> after 1 joint GN step {f(E1):.2f} dB -> 2 steps {f(E2):.2f} dB  (CRB_SOBI/CRB_X {np.mean(10*np.log10(cO/cX)):.3f} dB)', flush=True)
