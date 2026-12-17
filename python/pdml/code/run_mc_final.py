import numpy as np, json, sys, time
from numpy.linalg import inv
from core import Scen, gen, sobi, match, dml
db = lambda x: 10*np.log10(x)
def mc(tag, ntr=300, T=1000, seed=5, **kw):
    t0 = time.time(); sc = Scen(**kw); rng = np.random.default_rng(seed)
    crb = np.diag(inv(sc.J_rot()))[sc.ith]; cp = np.concatenate([np.diag(c) for c in sc.C_pdml()])
    E1, E2 = [], []
    for _ in range(ntr):
        Yh = match(sobi(gen(sc, T, rng), sc.K), sc.Y); e1, e2 = [], []
        for k in range(sc.K):
            Yo = np.delete(Yh, k, 1)
            e1.append(dml(Yh[:, k], Yo, sc.th[k], True)-sc.th[k]); e2.append(dml(Yh[:, k], Yo, sc.th[k], False)-sc.th[k])
        E1.append(np.concatenate(e1)); E2.append(np.concatenate(e2))
    m1, m2 = np.mean(np.array(E1)**2, 0)*T, np.mean(np.array(E2)**2, 0)*T
    r = dict(tag=tag, ntr=ntr, T=T, snr=kw.get('snr'), th_mean=db(cp/crb).mean(), mc_mean=db(m1/crb).mean(), th_max=db(cp/crb).max(),
             mc_at_argmax=db(m1/crb)[np.argmax(cp/crb)], ratio=float(np.mean(m1/cp)), plain_mean=db(m2/crb).mean())
    print(f"{tag:16s} SNR={r['snr']} T={T} n={ntr} | PDML mean: theory {r['th_mean']:6.2f} MC {r['mc_mean']:6.2f} dB | worst angle: theory {r['th_max']:6.2f} MC {r['mc_at_argmax']:6.2f} dB"
          f" | MC/theory {r['ratio']:.3f} | plain DML MC {r['plain_mean']:6.2f} dB | {time.time()-t0:.0f}s", flush=True)
    return r
if __name__ == '__main__':
    out = [mc('K=3', snr=20, centers=(-6., 0., 6.), rho=(0.7, -0.3, 0.2), seed=31),
           mc('Delta=3', snr=20, Delta=3, seed=32),
           mc('Delta=12', snr=10, Delta=12, seed=33, ntr=400)]
    json.dump(out, open('../logs/mc_final.json', 'w'), indent=1, default=float)
