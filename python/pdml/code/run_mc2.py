import numpy as np, json, sys
from run_mc import run
out=[]
out.append(run(snr=0, ntr=400, tag='main'))
out.append(run(snr=20, ntr=2000, seed=7, tag='main-2k'))
out.append(run(snr=20, T=5000, ntr=600, seed=8, tag='main-T5k'))
json.dump(out, open('../logs/mc_main2.json','w'), default=float, indent=1)
