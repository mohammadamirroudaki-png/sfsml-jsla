import numpy as np
from core import *
print('SNR | actual | eps_tot | eps_SN | epsbar | eta_S (stable) | max|Delta_S| scaled | minEig(Delta_S)/||Delta_S||')
for snr in (-5, 0, 5, 10, 15, 20, 25, 30):
    m = Model(centers=(-3, 3), snr_db=snr); b = amuse_bound_terms2(m)
    ok = b['actual'] <= b['eps_tot']*(1+1e-6) <= (b['eps_SN']+b['eta_S'])*(1+1e-6)
    print(f"{snr:3d} | {b['actual']:.2e} | {b['eps_tot']:.2e} | {b['eps_SN']:.2e} | {b['epsbar']:.2e} | {b['eta_S']:.2e} | {b['normDeltaS_scaled']:.2e} | {b['minEigDeltaS']:+.1e} {'OK' if ok else 'VIOLATED'}")
