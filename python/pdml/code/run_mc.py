import numpy as np, sys, json, time
from numpy.linalg import inv
from core import Scen, gen, sobi, match, dml
db = lambda x: 10*np.log10(x)
def run(snr=10, T=1000, ntr=400, variant='amuse', rho=(0.7, -0.3), seed=1, tag=''):
    sc = Scen(snr=snr, rho=rho); rng = np.random.default_rng(seed)
    crb = np.diag(inv(sc.J_rot()))[sc.ith]; cp = np.concatenate([np.diag(c) for c in sc.C_pdml()])
    Us, Un = sc.subspaces(); Gi = inv(sc.Y.conj().T@sc.Y)
    lags, mode, nc = {'amuse': ((1,), 'herm', True), 'sobi3': ((1, 2, 3), 'herm', True),
                      'both': ((1,), 'both', True), 'plainwhite': ((1,), 'herm', False)}[variant]
    E1, E2, NS = [], [], []
    for _ in range(ntr):
        X = gen(sc, T, rng); Yh = match(sobi(X, sc.K, lags, mode, nc), sc.Y)
        e1, e2 = [], []
        for k in range(sc.K):
            Yo = np.delete(Yh, k, 1)
            e1.append(dml(Yh[:, k], Yo, sc.th[k], True)-sc.th[k])
            e2.append(dml(Yh[:, k], Yo, sc.th[k], False)-sc.th[k])
        E1.append(np.concatenate(e1)); E2.append(np.concatenate(e2))
        NS.append([np.linalg.norm(Un.conj().T@Yh[:, k])**2*T/(16-sc.K) for k in range(sc.K)])
    m1, m2 = np.mean(np.array(E1)**2, 0)*T, np.mean(np.array(E2)**2, 0)*T
    ns = np.mean(NS, 0)/np.array([sc.sig2*(1+sc.sig2*Gi[k, k].real) for k in range(sc.K)])
    r = dict(tag=tag, snr=snr, T=T, ntr=ntr, variant=variant, rho=str(rho),
             pdml_mc=db(m1/crb).mean(), pdml_th=db(cp/crb).mean(), ratio_mc_th=np.mean(m1/cp),
             plain_mc=db(m2/crb).mean(), ns_ratio=ns.tolist())
    print(f"{tag:10s} SNR={snr:3d} T={T:5d} n={ntr} {variant:10s} | PDML MC {r['pdml_mc']:6.2f} dB  theory {r['pdml_th']:6.2f} dB"
          f"  (MC/theory {r['ratio_mc_th']:.3f}) | plain DML MC {r['plain_mc']:6.2f} dB | noise-sub var ratio {np.round(ns,3)}", flush=True)
    return r
if __name__ == '__main__':
    t0 = time.time(); out = []
    for snr in [0, 10, 20, 30]: out.append(run(snr=snr, tag='main'))
    print(f"time {time.time()-t0:.0f}s"); json.dump(out, open('../logs/mc_main.json', 'w'), default=float, indent=1)
