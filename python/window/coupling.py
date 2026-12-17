import numpy as np
from core05 import *
sc = Scenario(); rng = np.random.default_rng(11)
cf_worst, pred4, nomc = [], [], []
for t in range(200):
    k = t % 2; g0 = Group(sc, k); th = g0.th.copy()
    th[C_] += rng.uniform(-0.7, 0.7, 2)*deg; th[F_] += rng.uniform(-1, 1, 2)*deg
    g = Group(sc, k, th=th, al=g0.al*np.exp(1j*rng.uniform(-np.pi, np.pi, 4)))
    c = 1 - np.diag(g.Vc)/np.diag(g.C)[C_]                 # coupling factor per cluster angle
    cf_worst.append(c.max()); pred4.append(np.max(dB(1 + 3*c)))
for k in range(2):
    g = Group(sc, k); nomc.append(1 - np.diag(g.Vc)/np.diag(g.C)[C_])
print("nominal coupling factors (g1, g2):", np.round(np.array(nomc), 3))
print("worst-angle coupling factor over 200 geometries: median %.3f (Vc/C = %.2f dB), p90 %.3f" % (np.median(cf_worst), dB(1-np.median(cf_worst)), np.percentile(cf_worst, 90)))
print("certificate prediction for lambda=4 (worst angle): median %.2f dB, p90 %.2f dB (table: 5.65 / 5.90)" % (np.median(pred4), np.percentile(pred4, 90)))
