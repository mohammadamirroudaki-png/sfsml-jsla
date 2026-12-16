"""Explicit (fixed-step) chain: AMUSE -> per-source FB pencil -> n PDML Gauss-Newton steps -> one SML-monopulse step."""
import numpy as np, sys
from lb_core import scenario, steer, gen_data, match
from lb_gen import pdml_gn
from w07_core import Model, scoring
from w07_theory import sandwich_theta
from closed_form import amuse
from mp07 import mp
N=16; K=2; T=1000; rhos=(0.7,-0.3); m=Model(N,[4,4]); g=scenario(N)
ths=[x[0] for x in g]; als=[x[1] for x in g]
def ss(v,th0):
    out=np.empty_like(v)
    for k in range(2):
        idx=np.arange(4*k,4*k+4); o=np.argsort(th0[idx]); out[idx[o]]=np.sort(v[idx])
    return out
for snr in (0,10,20,30):
    s2=10**(-snr/10); eta0=m.pack(ths,als,s2); Y=m.V(eta0); th0=eta0[:8]; sd=np.sqrt(np.diag(sandwich_theta(m,eta0,rhos)[0])/T)
    acc={n:[] for n in (0,1,2,3)}; accs=[]; fail={n:0 for n in acc}
    for r in range(150):
        X=gen_data(np.random.default_rng(int(6e5+r+100*snr)),Y,rhos,s2,T); Yh,s2h,R0=amuse(X,K); Yh=match(Yh,Y); hs,_,_=scoring(m,eta0,R0)
        accs.append((ss(hs[:8],th0)-th0)/sd)
        for n in acc:
            tt,aa=[],[]
            for k in range(K):
                y=Yh[:,k]; Yo=np.delete(Yh,k,axis=1); t=mp(y,4)
                if n>0: t=pdml_gn(y,Yo,t,steps=n)
                t=np.arcsin(np.sin(t)); a=np.linalg.lstsq(np.hstack([steer(N,t),Yo]),y,rcond=None)[0][:4]; o=np.argsort(-np.abs(a)); tt.append(t[o]); aa.append(a[o])
            e=m.pack(tt,aa,s2h); _,rc,_=scoring(m,e,R0,maxit=1,record=(1,))
            fail[n]+=T*(m.loglik(rc[1],R0)-m.loglik(hs,R0))<-10; acc[n].append((ss(np.arcsin(np.sin(rc[1][:8])),th0)-th0)/sd)
    print('SNR %2d: SML(true) %+.2f dB | one SML step after n PDML-GN steps: '%(snr,10*np.log10(np.mean(np.array(accs)**2)))+' '.join('n=%d %+.2f (fail %d)'%(n,10*np.log10(np.mean(np.array(acc[n])**2)),fail[n]) for n in acc))
