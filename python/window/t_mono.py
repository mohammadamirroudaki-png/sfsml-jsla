# Is the 'same-data' covariance monotone under enlarging the discarded subspace E (E1 subset E2)?
import numpy as np
from core05 import *
sc = Scenario(); rng = np.random.default_rng(0)
viol = 0; worst = 0; tot = 0
for trial in range(300):
    k = trial % 2; g = Group(sc, k)
    # random geometry perturbation for diversity
    th = g.th.copy(); th[C_] += rng.uniform(-0.7, 0.7, 2)*deg; th[F_] += rng.uniform(-1, 1, 2)*deg
    al = g.al*np.exp(1j*rng.uniform(-np.pi, np.pi, 4)); g = Group(sc, k, th=th, al=al)
    e2 = rng.integers(2, 9); Eb = rng.standard_normal((g.N, e2)) + 1j*rng.standard_normal((g.N, e2))
    if rng.random() < 0.5:   # structured: steering vectors at random directions
        Eb = sv(np.arcsin(rng.uniform(-1, 1, e2)), g.N)
    e1 = rng.integers(1, e2)
    C1 = g.cov(Eb[:, :e1]); C2 = g.cov(Eb)
    d = np.linalg.eigvalsh(C2 - C1); rel = d.min()/np.abs(np.diag(g.C)[C_]).max()
    tot += 1
    if rel < -1e-9: viol += 1; worst = min(worst, rel)
print("nested E1 in E2, same-data model: violations of C(E2) >= C(E1): %d / %d, worst rel. min-eig %.3e" % (viol, tot, worst))
# also: independent-input model (Sf = C_ff): expected NOT monotone
viol = 0
for trial in range(300):
    k = trial % 2; g = Group(sc, k); e2 = rng.integers(2, 9)
    Eb = sv(np.arcsin(rng.uniform(-1, 1, e2)), g.N); e1 = rng.integers(1, e2)
    d = np.linalg.eigvalsh(g.cov(Eb, 'ind') - g.cov(Eb[:, :e1], 'ind'))
    if d.min() < -1e-9*np.abs(np.diag(g.C)[C_]).max(): viol += 1
print("independent-input model: violations: %d / 300" % viol)
