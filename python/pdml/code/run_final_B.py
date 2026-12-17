import numpy as np, time, json
from core import Scen
from final import Fixed, exact, db
t0 = time.time(); rng = np.random.default_rng(2026); recs = []
def check(lab, sc, F=None):
    F = Fixed(sc) if F is None else F
    lmin = np.linalg.eigvalsh(F.Ab).min()/np.linalg.eigvalsh(F.Ab).max()
    r = exact(sc, F); a = r['act']; tol = 1+1e-9
    ok = bool(np.all(a <= r['c2']*tol) and np.all(r['c2'] <= r['c3']*tol) and np.all(r['c3'] <= r['c1']*tol) and np.all(r['c1'] <= r['c0']*tol))
    tight = float(np.min((a-1)/(r['c2']-1))); fo = 1+sc.sig2*F.kap
    rec = dict(lab=lab, K=sc.K, snr=sc.snr, act_dB=db(a.max()), fo_dB=db(fo.max()), c2_dB=db(r['c2'].max()), c1_dB=db(r['c1'].max()),
               ok=ok, tight_min=tight, errL=F.errL, kap_err=float(np.max(np.abs(F.kapL/F.kap-1))), cond=lmin)
    recs.append(rec)
    print(f"{lab:22s} K={sc.K} SNR={sc.snr:6.2f} | exact {rec['act_dB']:7.4f} | 1st {rec['fo_dB']:7.4f} | c2 {rec['c2_dB']:7.4f} | c1 {rec['c1_dB']:7.4f} dB | chain {ok} | (act-1)/(c2-1)>={tight:.3f} | L err {F.errL:.1e}", flush=True)
for D in [40, 20, 12, 8, 4, 3, 2]: check(f"Delta={D}", Scen(snr=10, Delta=D))
for r2 in [0.0, 0.3, 0.5, 0.65, 0.68]: check(f"rho2={r2}", Scen(snr=10, rho=(0.7, r2)))
dop = (0.7*np.exp(0.6j), 0.6*np.exp(-0.9j)); F = Fixed(Scen(snr=10, rho=dop))
for snr in [0, 10, 20, 30]: check("Doppler", Scen(snr=snr, rho=dop), F)
k3 = dict(centers=(-6., 0., 6.), rho=(0.7, -0.3, 0.2)); F = Fixed(Scen(snr=10, **k3))
for snr in [0, 10, 20, 30]: check("K=3", Scen(snr=snr, **k3), F)
n = 0
while n < 16:
    K = int(rng.choice([2, 2, 3])); Dl = rng.uniform(3, 25)
    centers = (-Dl/2, Dl/2) if K == 2 else (-Dl, 0., Dl); offs, als = [], []
    for k in range(K):
        nn = rng.uniform(1.5, 3); offs.append((-nn, nn*rng.uniform(.8, 1.2), -rng.uniform(8, 16), rng.uniform(10, 20)))
        al = rng.uniform(.4, 1, 4)*np.exp(1j*rng.uniform(0, 2*np.pi, 4)); al[0] = 1; als.append(al)
    rho = rng.uniform(.3, .8, K)*np.exp(1j*rng.uniform(-1.2, 1.2, K)) if rng.random() < .3 else rng.uniform(-.8, .8, K)
    if np.min(np.diff(np.sort(np.real(rho)))) < .1: continue
    sc = Scen(snr=rng.uniform(-5, 30), centers=centers, offs_list=offs, alphas=als, rho=tuple(rho))
    if np.linalg.eigvalsh(sc.Abar()).min() < 1e-8: continue
    check(f"random #{n+1}", sc); n += 1
print(f"ALL chains hold: {all(r['ok'] for r in recs)} over {len(recs)} configs; min (act-1)/(c2-1) = {min(r['tight_min'] for r in recs):.3f}; "
      f"max L err {max(r['errL'] for r in recs):.1e}; max kappa err {max(r['kap_err'] for r in recs):.1e}; time {time.time()-t0:.0f}s")
json.dump(recs, open('../logs/final_B.json', 'w'), indent=1, default=float)
