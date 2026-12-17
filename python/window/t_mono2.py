import numpy as np
from core05 import *
sc = Scenario(); rng = np.random.default_rng(1)
# (a) per-angle (diagonal) monotonicity for random nested E, same-data model
v = 0; worst = 0; n = 2000
for t in range(n):
    k = t % 2; g = Group(sc, k)
    th = g.th.copy(); th[C_] += rng.uniform(-0.7, 0.7, 2)*deg; th[F_] += rng.uniform(-1, 1, 2)*deg
    g = Group(sc, k, th=th, al=g.al*np.exp(1j*rng.uniform(-np.pi, np.pi, 4)))
    e2 = rng.integers(2, 10)
    Eb = sv(np.arcsin(rng.uniform(-1, 1, e2)), g.N) if rng.random() < 0.5 else rng.standard_normal((g.N, e2))+1j*rng.standard_normal((g.N, e2))
    e1 = rng.integers(1, e2); r = np.diag(g.cov(Eb))/np.diag(g.cov(Eb[:, :e1])) - 1
    if r.min() < -1e-9: v += 1; worst = min(worst, r.min())
print("(a) per-angle monotonicity, random nested E: violations %d / %d, worst relative decrease %.2e" % (v, n, worst))
# (b) overlap nesting with the SAME window: stride l vs stride m*l (S_{ml} subset S_l), same-data model, random geometries
v = 0; worst = 0; cnt = 0
for t in range(600):
    k = t % 2; g0 = Group(sc, k)
    th = g0.th.copy(); th[C_] += rng.uniform(-0.7, 0.7, 2)*deg; th[F_] += rng.uniform(-1, 1, 2)*deg
    g = Group(sc, k, th=th, al=g0.al*np.exp(1j*rng.uniform(-np.pi, np.pi, 4)))
    ns = int(rng.integers(3, 9)); w = window_sinr(ns, g0.sector, g.th[F_])
    for l1, l2 in [(1, 2), (1, 3), (2, 4), (1, ns)]:
        if l2 > ns or (g.N-ns) % l2 or (g.N-ns)//l2+1 < 4: continue
        r1 = np.diag(g.cov(extra_from_window(g, w, l1))); r2 = np.diag(g.cov(extra_from_window(g, w, l2)))
        cnt += 1; d = (r2/r1 - 1).min()
        if d < -1e-9: v += 1; worst = min(worst, d)
print("(b) overlap nesting (same window, stride l | l'), same-data model: violations %d / %d, worst %.2e" % (v, cnt, worst))
