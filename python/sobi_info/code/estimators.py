import numpy as np
from scipy.signal import lfilter
from scipy.optimize import least_squares
from core import *

def gen_data(m, T, rng, burn=300):
    K, N = m.K, m.N
    s = np.zeros((K, T+burn), complex)
    for k in range(K):
        r = m.rho[k]
        e = (rng.standard_normal(T+burn)+1j*rng.standard_normal(T+burn))/np.sqrt(2)*np.sqrt(1-abs(r)**2)
        s[k] = lfilter([1], [1, -r], e)
    s = s[:, burn:]
    n = np.sqrt(m.sigma2/2)*(rng.standard_normal((N, T))+1j*rng.standard_normal((N, T)))
    return m.Y@s+n

def sample_covs(x, L):
    T = x.shape[1]
    R0 = x@x.conj().T/T
    Rs = [x[:, u:]@x[:, :T-u].conj().T/T for u in range(1, L+1)]
    return R0, Rs

def omega_to_Y(w, N, K):
    nk = 2*N-1; Y = np.zeros((N, K), complex)
    for k in range(K):
        b = w[k*nk:(k+1)*nk]
        Y[0, k] = b[0]; Y[1:, k] = b[1:N]+1j*b[N:2*N-1]
    return Y, w[-1]

def gauge(Y): return Y*np.exp(-1j*np.angle(Y[0]))[None, :]

class Fitter:
    def __init__(s, m, Sw):
        s.m = m; s.phi0 = pack(m); s.np_ = m.idx_sig+1   # structural params + sigma2 (rho excluded: no information in omega)
        w, V = np.linalg.eigh(Sw); keep = w > w.max()*1e-14
        s.Wh = (V[:, keep]/np.sqrt(w[keep])).T           # whitening: Wh^T Wh = Sw^+
        s.nk = 2*m.N-1
        s.Wk = []
        for k in range(m.K):
            rows = np.arange(k*s.nk, (k+1)*s.nk); C = Sw[np.ix_(rows, rows)]
            w, V = np.linalg.eigh(C); kp = w > w.max()*1e-14
            s.Wk.append((V[:, kp]/np.sqrt(w[kp])).T)
    def omega_model(s, p):
        phi = s.phi0.copy(); phi[:s.np_] = p
        return omega_vec(gauge(Y_phi(s.m, phi)), p[-1])
    def joint_wls(s, w_hat):
        f = lambda p: s.Wh@(w_hat-s.omega_model(p))
        r = least_squares(f, s.phi0[:s.np_], method='lm', xtol=1e-13, ftol=1e-13, gtol=1e-13)
        return r.x[:s.m.nth]
    def group_wls(s, w_hat, k):
        m = s.m; cols = m.group_cols(k)
        rows = np.arange(k*s.nk, (k+1)*s.nk)
        def f(pk):
            p = s.phi0[:s.np_].copy(); p[cols] = pk
            return s.Wk[k]@(w_hat[rows]-s.omega_model(p)[rows])
        r = least_squares(f, s.phi0[cols], method='lm', xtol=1e-13, ftol=1e-13, gtol=1e-13)
        return r.x[:m.M]
    def steer(s, th): return np.exp(1j*np.pi*s.m.n[:, None]*np.sin(th)[None, :])
    def varpro(s, yk, Pp, th0):
        def f(th):
            B = Pp@s.steer(th); z = Pp@yk
            b = np.linalg.lstsq(B, z, rcond=None)[0]; r = z-B@b
            return np.concatenate([r.real, r.imag])
        r = least_squares(f, th0, method='lm', xtol=1e-13, ftol=1e-13, gtol=1e-13)
        return r.x
    def group_nls(s, Yh, k, project):
        N = s.m.N; l = 1-k
        if project:
            yl = Yh[:, l]; Pp = np.eye(N)-np.outer(yl, yl.conj())/np.vdot(yl, yl).real
        else:
            Pp = np.eye(N)
        return s.varpro(Yh[:, k], Pp, s.m.ang[k])
    def all_estimates(s, Yh, sig2):
        w_hat = omega_vec(Yh, sig2)
        out = {}
        out['joint_wls'] = s.joint_wls(w_hat)
        out['group_wls'] = np.concatenate([s.group_wls(w_hat, k) for k in range(s.m.K)])
        out['group_pnls'] = np.concatenate([s.group_nls(Yh, k, True) for k in range(s.m.K)])
        out['group_nls'] = np.concatenate([s.group_nls(Yh, k, False) for k in range(s.m.K)])
        return out

def sandwich(fitter, Sw, h=1e-6):
    """first-order asymptotic covariance (per-sample) of each estimator: H Sw H^T with H = d theta_hat / d omega (FD)"""
    m = fitter.m; w0 = omega_true(m)
    H = {}
    cols = {k: [] for k in ('joint_wls', 'group_wls', 'group_pnls', 'group_nls')}
    for j in range(len(w0)):
        hp = h*max(1, abs(w0[j]))
        ep = w0.copy(); em = w0.copy(); ep[j] += hp; em[j] -= hp
        Ep = fitter.all_estimates(*omega_to_Y(ep, m.N, m.K)); Em = fitter.all_estimates(*omega_to_Y(em, m.N, m.K))
        for k in cols: cols[k].append((Ep[k]-Em[k])/(2*hp))
    return {k: np.array(v).T@Sw@np.array(v) for k, v in cols.items()}
