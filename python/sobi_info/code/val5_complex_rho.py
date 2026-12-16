"""Complex AR(1) coefficients (Doppler-shifted sources): validation of the model code, of Theorems 2-3 with complex rho,
and of the general part of Theorem 4 (SOBI keeps only lag-0 noise-subspace information)."""
import numpy as np, time
from core import *
np.set_printoptions(precision=4, suppress=True, linewidth=150)
RHO = (0.7*np.exp(0.6j), 0.6*np.exp(-0.9j))
m = Model(centers=(-3, 3), snr_db=10, rhos=RHO)
phi = pack(m); print('complex mode:', m.rho_complex, ' npar', m.npar, ' rho params', m.idx_rho)
for tau in (0, 1, -1, 2):
    dR = m.dR(tau); err = 0
    for p in range(m.npar):
        h = 1e-6*max(1, abs(phi[p])); e = np.zeros_like(phi); e[p] = h
        fd = (R_phi(m, phi+e, tau)-R_phi(m, phi-e, tau))/(2*h)
        err = max(err, np.abs(fd-dR[p]).max()/max(1e-12, np.abs(dR[p]).max()))
    print(f'tau={tau:2d}: max rel err analytic dR vs FD = {err:.1e}')
JX = J_full(m)
for L in (1, 2, 3):
    Om, D, sel = stats_setup(m, L); Jr = info(D, Om)
    print(f'L={L}: loss J_r(L) vs J_X (dB, max over angles) = {(10*np.log10(theta_crb_diag(Jr, 8)/theta_crb_diag(JX, 8))).max():.2e};  min eig(JX-Jr)/||JX|| = {np.linalg.eigvalsh(JX-Jr).min()/np.abs(JX).max():.1e}')
U, Us, Un = eig_basis(m)
for L in (1, 2):
    Om, D, sel = stats_setup(m, L, U=U); lab = block_labels(m.N, m.K, L, sel)
    cross = max(np.abs(Om[np.ix_(lab == a, lab == b)]).max() for a, b in (('SS', 'SN'), ('SS', 'NN'), ('SN', 'NN')))/np.abs(Om).max()
    Jb = {b: info(D[lab == b], Om[np.ix_(lab == b, lab == b)]) for b in ('SS', 'SN', 'NN')}
    Jr = info(D, Om); add = np.abs(Jr-sum(Jb.values())).max()/np.abs(Jr).max()
    Jc = J_SN_closed(m, Xi_window(m, list(range(-L, L+1))))
    print(f'L={L}: cross-block/||Omega|| = {cross:.1e}; additivity = {add:.1e}; closed-form J_SN vs Bartlett = {np.abs(Jc-Jb["SN"]).max()/np.abs(Jb["SN"]).max():.1e}')
JXsn = J_SN_closed(m, Xi_full(m))
# Whittle split check: J_X - J_SN(Xi_inf) must equal SS+NN parts (PSD, no sigma^-2 part): check via L large Bartlett SS+NN
Om, D, sel = stats_setup(m, 6, U=U); lab = block_labels(m.N, m.K, 6, sel)
Jsn6 = info(D[lab == 'SN'], Om[np.ix_(lab == 'SN', lab == 'SN')])
print(f'J_SN(Xi_inf) vs Bartlett SN block with L=6: rel diff {np.abs(JXsn-Jsn6).max()/np.abs(JXsn).max():.1e}')
