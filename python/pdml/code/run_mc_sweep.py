import numpy as np, json
from run_mc_final import mc
out = []
for snr in [0, 5, 10, 15, 20, 25, 30]: out.append(mc('main', snr=snr, ntr=1000, seed=100+snr))
for snr in [0, 5]: out.append(mc('main T=5000', snr=snr, ntr=500, T=5000, seed=200+snr))
out.append(mc('K=3 (n=2000)', snr=20, centers=(-6., 0., 6.), rho=(0.7, -0.3, 0.2), seed=41, ntr=2000))
out.append(mc('Delta=3 (n=2000)', snr=20, Delta=3, seed=42, ntr=2000))
json.dump(out, open('../logs/mc_sweep.json', 'w'), indent=1, default=float)
