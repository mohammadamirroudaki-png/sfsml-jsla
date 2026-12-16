import numpy as np, pickle
from core import *
from thm2_check import J_r_spectral
out = {}
for snr in (0, 10):
    m = Model(N=6, centers=(-20, 20), offs=(-3, 4), snr_db=snr, rho_unknown=True)
    JX = J_full(m, ngrid=4096); vals = []
    for L in range(0, 6):
        Om, D, sel = stats_setup(m, L); Jb = info(D, Om)
        vals.append(np.trace(np.linalg.solve(JX, JX-Jb)))
    out[snr] = vals; print(snr, np.array(vals))
pickle.dump(out, open('thm2_decay.pkl', 'wb'))
