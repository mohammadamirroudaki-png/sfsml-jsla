"""MP block card: split the pencil error on the SOBI output into its leakage part and its noise part (nominal geometry, T=1000).
 MP(yhat)        : pencil on the SOBI output (what the chain uses)
 MP(yhat-leak)   : same, after removing the component along the OTHER sources' true signatures (oracle, noise part only)
 PDML            : per-source projected fit started at MP(yhat)
 all relative to the iid-SML theory (mean over the 8 angles, dB)."""
import numpy as np, time
from lb_core import scenario, steer, gen_data, sobi, match
from lb_gen import pdml_gn
from w07_core import Model
from w07_theory import sandwich_theta
from mp07 import mp
N=16; K=2; g=scenario(N); m=Model(N,[4,4]); rhos=(0.7,-0.3); T=1000
ths=[x[0] for x in g]; als=[x[1] for x in g]; th0=np.concatenate([np.sort(t) for t in ths])
t0=time.time()
for snr in (0,10,20,30):
    s2=10**(-snr/10); eta0=m.pack(ths,als,s2); Y=m.V(eta0)
    sw=np.diag(sandwich_theta(m,eta0,rhos)[0]); sd2=np.concatenate([sw[m.ith[k]][np.argsort(ths[k])] for k in range(K)])/T
    rng=np.random.default_rng(900+snr); E={'mp':[],'mp_noleak':[],'pdml':[]}
    for r in range(200):
        X=gen_data(rng,Y,rhos,s2,T); Yh,s2h=sobi(X,K); Yh=match(Yh,Y); row={k:[] for k in E}
        for k in range(K):
            y=Yh[:,k]; Yo=np.delete(Yh,k,axis=1); b=np.linalg.lstsq(Y,y,rcond=None)[0]
            y_nl=y-np.delete(Y,k,axis=1)@np.delete(b,k)
            t=mp(y,4); row['mp'].append(np.sort(t)); row['mp_noleak'].append(np.sort(mp(y_nl,4)))
            row['pdml'].append(np.sort(pdml_gn(y,Yo,t,steps=8)))
        for k in E: E[k].append(np.concatenate(row[k])-th0)
    out=[]
    for k in E:
        e=np.array(E[k]); ok=(np.abs(e)/np.sqrt(sd2)).max(1)<30
        out.append('%s %+.1f'%(k,np.mean(10*np.log10(np.mean(e[ok]**2,0)/sd2))))
    print('SNR %2d dB: '%snr+' | '.join(out))
print('%.0f s'%(time.time()-t0))
