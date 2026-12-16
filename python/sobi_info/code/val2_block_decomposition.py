import numpy as np, time
from core import *
np.set_printoptions(precision=4, suppress=True, linewidth=160)
for snr in (0, 10):
    m = Model(centers=(-3, 3), snr_db=snr, rho_unknown=True)
    U, Us, Un = eig_basis(m)
    for L in (1, 2):
        Om, D, sel = stats_setup(m, L, U=U)
        lab = block_labels(m.N, m.K, L, sel)
        Jr = info(D, Om)
        tot = 0; Jb = {}
        for b in ('SS', 'SN', 'NN'):
            ib = np.where(lab == b)[0]
            Jb[b] = info(D[ib], Om[np.ix_(ib, ib)])
        cross = max(np.abs(Om[np.ix_(np.where(lab == a)[0], np.where(lab == b)[0])]).max() for a, b in (('SS', 'SN'), ('SS', 'NN'), ('SN', 'NN')))
        add = np.abs(Jr-(Jb['SS']+Jb['SN']+Jb['NN'])).max()/np.abs(Jr).max()
        W = list(range(-L, L+1))
        Jsn_c = J_SN_closed(m, Xi_window(m, W))
        e_sn = np.abs(Jsn_c-Jb['SN']).max()/np.abs(Jb['SN']).max()
        print(f'SNR={snr} L={L}: max|cross-block Omega|={cross:.1e} (|Omega|max={np.abs(Om).max():.1e}); additivity rel err={add:.1e}; SN closed-form vs Bartlett rel err={e_sn:.1e}')
    # full data split
    JX = J_full(m)
    JXsn = J_SN_closed(m, Xi_full(m))
    # SS part via Whittle on projected spectrum: compute J_full minus SN minus NN(sigma2) check by computing SS directly
    print('   ||J_SN,X|| / ||J_X|| = %.3f' % (np.abs(JXsn).max()/np.abs(JX).max()))
    print('   Xi_0 =\n', Xi_window(m, [0]).round(6), '\n   Xi_1 =\n', Xi_window(m, [-1, 0, 1]).round(6), '\n   Xi_inf =\n', Xi_full(m).round(6))
