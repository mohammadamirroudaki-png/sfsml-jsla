"""Theorem 6: CRB_AMUSE <= (1 + eps_SN + eta_S) CRB_X <= (1 + epsbar + eta_S) CRB_X, checked on all sweeps
(including the similar-spectra cases where eps_SN alone was exceeded) and on random geometries."""
import numpy as np, pickle
from core import *
A1 = ALPHA_DEFAULT[0]; A2 = ALPHA_DEFAULT[1]
rows = []
def run(tag, m):
    b = amuse_bound_terms2(m); b['tag'] = tag
    ok = b['actual'] <= b['eps_tot']*(1+1e-9) and b['eps_tot'] <= (b['eps_SN']+b['eta_S'])*(1+1e-9) and b['eps_SN'] <= b['epsbar']*(1+1e-9)
    b['ok'] = ok; rows.append(b)
    print(f"{tag:28s} actual={b['actual']:.2e} <= eps_tot={b['eps_tot']:.2e} <= eps_SN+eta_S={b['eps_SN']+b['eta_S']:.2e} (eps_SN={b['eps_SN']:.2e}, epsbar={b['epsbar']:.2e}, eta_S={b['eta_S']:.2e}) minEig(Delta_S)={b['minEigDeltaS']:+.1e}  {'OK' if ok else 'VIOLATED'}", flush=True)
print('--- SNR sweep (Delta=6)')
for snr in (-5, 0, 5, 10, 15, 20, 25, 30):
    run(f'SNR={snr}', Model(centers=(-3, 3), snr_db=snr))
print('--- spectral similarity (10 dB)')
for r2 in (-0.3, 0.3, 0.5, 0.6, 0.65, 0.68):
    run(f'rho2={r2}', Model(centers=(-3, 3), snr_db=10, rhos=(0.7, r2)))
print('--- spatial correlation')
for snr in (10, 0):
    for D, eta in [(2, 1), (2, .25), (2, .05), (1, .01), (.5, .003)]:
        run(f'SNR={snr} D={D} eta={eta}', Model(centers=(-D/2, D/2), snr_db=snr, alpha=np.array([A1, A1+eta*(A2-A1)])))
print('--- random geometries')
rng = np.random.default_rng(7)
for i in range(12):
    D = rng.uniform(2, 20); snr = rng.uniform(-3, 20)
    offs = (-rng.uniform(1, 3), rng.uniform(1, 3), -rng.uniform(8, 16), rng.uniform(8, 16))
    al = np.array([[1]+list(rng.uniform(.3, .9, 3)*np.exp(1j*rng.uniform(-np.pi, np.pi, 3))) for _ in range(2)])
    r1 = rng.uniform(.4, .85); r2 = rng.uniform(-.6, r1-.15)
    run(f'rand{i} D={D:.1f} snr={snr:.1f}', Model(centers=(-D/2, D/2), offs=offs, snr_db=snr, alpha=al, rhos=(r1, r2)))
pickle.dump(rows, open('thm6_bound_check.pkl', 'wb'))
print('ALL OK' if all(r['ok'] for r in rows) else 'SOME VIOLATED')
