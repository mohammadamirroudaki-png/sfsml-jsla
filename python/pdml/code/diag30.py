import numpy as np
from numpy.linalg import inv
from core import Scen, gen, sobi, match, dml
for snr, T in [(30, 1000), (30, 5000), (40, 1000)]:
    sc = Scen(snr=snr); rng = np.random.default_rng(7); cp = np.concatenate([np.diag(c) for c in sc.C_pdml()])
    Z = []; Zo = []
    for _ in range(600):
        X = gen(sc, T, rng); Yh = match(sobi(X, sc.K), sc.Y); e = []; eo = []
        for k in range(sc.K):
            Yo = np.delete(Yh, k, 1); e.append(dml(Yh[:, k], Yo, sc.th[k], True)-sc.th[k])
            # oracle: same estimator but with the TRUE other-group vectors (isolates the effect of S_-k errors)
            eo.append(dml(Yh[:, k], np.delete(sc.Y, k, 1), sc.th[k], True)-sc.th[k])
        Z.append(np.concatenate(e)/np.sqrt(cp/T)); Zo.append(np.concatenate(eo)/np.sqrt(cp/T))
    Z = np.array(Z); Zo = np.array(Zo)
    print(f"SNR {snr} T {T}: mean z^2 {np.mean(Z**2):.3f} (median-based {np.median(Z**2)/0.4549:.3f}), max|z| {np.abs(Z).max():.1f}, "
          f"bias/std {np.max(np.abs(Z.mean(0))):.3f} | oracle S_-k: mean z^2 {np.mean(Zo**2):.3f}, bias/std {np.max(np.abs(Zo.mean(0))):.3f}")
