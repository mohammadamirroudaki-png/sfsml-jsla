import numpy as np, time
from numpy.linalg import inv
from core import Scen
from final import Fixed, exact, db
t0 = time.time()
sc = Scen(snr=10); F = Fixed(sc)
print(f"[Thm2] closed-form leakage info L_k vs numerical Schur complement B_s (group blocks): rel err {F.errL:.2e}")
print(f"[Thm2] kappa closed form vs numeric: max rel diff {np.max(np.abs(F.kapL/F.kap-1)):.2e};  kappa = {np.round(F.kap,3)}")
print(f"[Thm3] lambda_B = {F.lamB:.3f};  [G^-1]_kk = {np.round(np.diag(F.Gi).real,4)}")
print("SNR | exact max  mean | 1st-ord max | cert c2   c3    c1    c0 (max, dB) | chain ok | SML/CRB max | PDML/SML max mean")
rows = []
for snr in [-5, 0, 5, 10, 15, 20, 25, 30, 40]:
    s = Scen(snr=snr); r = exact(s, F); a = r['act']
    ok = np.all(a <= r['c2']*(1+1e-9)) and np.all(r['c2'] <= r['c3']*(1+1e-9)) and np.all(r['c3'] <= r['c1']*(1+1e-9)) and np.all(r['c1'] <= r['c0']*(1+1e-9))
    csml = np.diag(s.C_sml()); ps = r['cp']/csml; sm = csml/r['crb']
    fo = 1+s.sig2*F.kap
    print(f"{snr:4d} | {db(a.max()):6.3f} {db(a).mean():6.3f} | {db(fo.max()):6.3f} | {db(r['c2'].max()):6.3f} {db(r['c3'].max()):6.3f} {db(r['c1'].max()):6.3f} {db(r['c0'].max()):6.3f} | {ok} | {db(sm.max()):6.3f} | {db(ps.max()):6.3f} {db(ps).mean():6.3f}")
    rows.append([snr, a.max(), db(a).mean(), fo.max(), r['c2'].max(), r['c3'].max(), r['c1'].max(), r['c0'].max(), sm.max(), ps.max(), db(ps).mean(), db(sm).mean()])
np.save('../logs/sweep_main.npy', np.array(rows))
# first-order coefficient check: (ratio-1)/eps -> kappa
for snr in [30, 40, 50]:
    s = Scen(snr=snr); r = exact(s, F); print(f"  SNR {snr}: max |((ratio-1)/eps)/kappa - 1| = {np.max(np.abs((r['act']-1)/s.sig2/F.kap-1)):.2e}")
# ---- Corollary 1(a): K = 1 ----
for rho, lab in [((0.0,), 'white'), ((0.7,), 'AR(1) 0.7'), ((0.5*np.exp(0.8j),), 'Doppler')]:
    for snr in [0, 10, 20]:
        s = Scen(snr=snr, centers=(0.,), rho=rho); cp = np.diag(s.C_pdml()[0]); crb = np.diag(inv(s.J_rot()))[s.ith]
        cs = np.diag(s.C_sml())
        print(f"[K=1 {lab:9s}] SNR {snr:2d}: |C_PDML/C_SML-1| = {np.max(np.abs(cp/cs-1)):.1e}   C_PDML/CRB_X-1 = {np.max(cp/crb-1):.3e}")
print(f"time {time.time()-t0:.0f}s")
