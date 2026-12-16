"""Nominal geometry: proposed one-step (MP+PDML start) vs converged vs truth-started SML, for given SNR and T."""
import numpy as np, sys, time, pickle
from lb_core import scenario, steer, gen_data, sobi, match
from lb_gen import pdml_gn
from w07_core import Model, scoring
from mp07 import mp
snr=float(sys.argv[1]); T=int(sys.argv[2]); n=int(sys.argv[3]); seed=int(sys.argv[4])
N=16; K=2; groups=scenario(N); m=Model(N,[4,4]); rhos=(0.7,-0.3); s2=10**(-snr/10)
ths=[g[0] for g in groups]; als=[g[1] for g in groups]; eta0=m.pack(ths,als,s2); Y=m.V(eta0); th0=eta0[:m.D]
rng=np.random.default_rng(seed); out=[]; t0=time.time()
for r in range(n):
    X=gen_data(rng,Y,rhos,s2,T); Rh=X@X.conj().T/T; Yh,s2h=sobi(X,K); Yh=match(Yh,Y); tt,aa=[],[]
    for k in range(K):
        y=Yh[:,k]; Yo=np.delete(Yh,k,axis=1); g=pdml_gn(y,Yo,mp(y,4),steps=8)
        a=np.linalg.lstsq(np.hstack([steer(N,g),Yo]),y,rcond=None)[0][:4]; o=np.argsort(-np.abs(a)); tt.append(g[o]); aa.append(a[o])
    e=m.pack(tt,aa,s2h); h,rc,_=scoring(m,e,Rh,record=(1,2)); hs,_,_=scoring(m,eta0,Rh)
    out.append(np.vstack([e[:m.D],rc[1][:m.D],rc[2][:m.D],h[:m.D],hs[:m.D]]))
pickle.dump(dict(snr=snr,T=T,th0=th0,out=np.array(out)),open('mcT_%g_%d.pkl'%(snr,T),'wb'))
print('snr %g T %d n %d %.0f s'%(snr,T,n,time.time()-t0))
