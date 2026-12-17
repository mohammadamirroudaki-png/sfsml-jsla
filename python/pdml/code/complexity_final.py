# Proposition 3: operation counts in complex multiply-accumulates (CMA), leading order.
import numpy as np
from math import comb
cE = 4.0                                     # Hermitian EVD constant (c_E N^3); implementation dependent
def c(m): return m**3/6 + m**2/2 + m         # Cholesky of m x m Gram + forward solve + squared norm
def cost_sml(N, T, Mk, G):                   # LOWER bound for joint grid-search SML (favourable to SML)
    D = sum(Mk); P = np.prod([float(comb(G, m)) for m in Mk])
    return dict(R=N*(N+1)*T/2, tab=G*(G+1)*N + G*N*N, search=P*c(D), points=P)
def cost_sp(N, T, Mk, G, L=1):               # SOBI (AMUSE / L lags) + projected DML per group
    K = len(Mk); sob = cE*N**3 + K*N*T + L*K*K*T + cE*K**3
    tab = sum(G*N*(2*K-1) + G*(G+1)*N/2 for _ in Mk); srch = sum(float(comb(G, m))*c(m) for m in Mk)
    return dict(R=N*(N+1)*T/2, sobi=sob, tab=tab, search=srch, points=sum(float(comb(G, m)) for m in Mk))
tot = lambda d: sum(v for k, v in d.items() if k != 'points')
if __name__ == '__main__':
    print(f"{'case':34s} {'SML points':>11s} {'SP points':>10s} {'SML CMA':>10s} {'SOBI+PDML CMA':>14s} {'speed-up':>10s} {'w/o R-hat':>10s}")
    rows = []
    for lab, N, T, Mk, G in [("K=2, M=2, G=25 (local)", 16, 1000, (2, 2), 25), ("K=2, M=2, G=200", 16, 1000, (2, 2), 200),
                             ("K=2, M=4, G=25 (no windows)", 16, 1000, (4, 4), 25), ("K=2, M=4, G=200", 16, 1000, (4, 4), 200),
                             ("K=3, M=2, G=25", 16, 1000, (2, 2, 2), 25), ("K=3, M=2, G=200", 16, 1000, (2, 2, 2), 200)]:
        a, b = cost_sml(N, T, Mk, G), cost_sp(N, T, Mk, G); S = tot(a)/tot(b); S2 = (tot(a)-a['R'])/(tot(b)-b['R'])
        print(f"{lab:34s} {a['points']:11.3e} {b['points']:10.3e} {tot(a):10.3e} {tot(b):14.3e} {S:10.3e} {S2:10.3e}")
        rows.append([lab, a['points'], b['points'], tot(a), tot(b), S, S2])
    import json; json.dump(rows, open('../logs/complexity_final.json', 'w'), indent=1)
