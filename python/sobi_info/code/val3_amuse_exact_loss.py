import numpy as np, time
from core import *
np.set_printoptions(precision=4, suppress=True, linewidth=160)
def schur_theta(J, nth, drop=()):
    keep = [p for p in range(J.shape[0]) if p not in drop]
    return np.linalg.inv(np.linalg.inv(J[np.ix_(keep, keep)])[:nth, :nth])
for snr in (-5, 0, 10):
    for ru in (True, False):
        m = Model(centers=(-3, 3), snr_db=snr, rho_unknown=ru)
        Om, D, sel = stats_setup(m, 1)
        Jr = info(D, Om)
        G, w0 = sobi_jacobian(m, 1, sel)
        Jo = info(G@D, G@Om@G.T)
        dSN = J_SN_closed(m, Xi_window(m, [-1, 0, 1]))-J_SN_closed(m, Xi_window(m, [0]))
        Jpred = Jr-dSN
        Fo = schur_theta(Jo, 8, drop=m.idx_rho)          # SOBI output: rho has zero information
        Fp = schur_theta(Jpred, 8)                         # prediction: rho is a nuisance of the input statistic
        Fr = schur_theta(Jr, 8)
        JX = J_full(m); FX = schur_theta(JX, 8)
        c = lambda F: np.diag(np.linalg.inv(F))
        print(f'SNR={snr:3d} rho_unknown={ru!s:5}: rel diff theta-FIM (SOBI-FD vs predicted) = {np.abs(Fo-Fp).max()/np.abs(Fo).max():.1e}')
        print('   loss SOBI vs input (dB)  FD  :', (10*np.log10(c(Fo)/c(Fr))).round(5))
        print('   loss SOBI vs input (dB)  pred:', (10*np.log10(c(Fp)/c(Fr))).round(5))
        print('   loss SOBI vs full data X (dB):', (10*np.log10(c(Fo)/c(FX))).round(5))
