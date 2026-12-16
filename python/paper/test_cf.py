import numpy as np, sys
from lb_core import scenario, steer, gen_data, match, random_geometry, d2r
from w07_core import Model, scoring
from w07_theory import sandwich_theta
from closed_form import amuse, joint_pencil, assign
mode=sys.argv[1]; Lp=int(sys.argv[2]); n=int(sys.argv[3]); N=16; K=2; T=1000; rhos=(0.7,-0.3); m=Model(N,[4,4])
def ss(v,th0):
    out=np.empty_like(v)
    for k in range(2):
        idx=np.arange(4*k,4*k+4); o=np.argsort(th0[idx]); out[idx[o]]=np.sort(v[idx])
    return out
for snr in (0,10,20,30):
    s2=10**(-snr/10); acc={'start':[],'one':[],'sml':[]}; bad=0; fail=0; sc=[]
    for r in range(n):
        grp=scenario(N) if mode=='nom' else random_geometry(np.random.default_rng(1000+r%60),far_lo=10,far_hi=20)
        ths=[g[0] for g in grp]; als=[g[1]*np.sqrt(N)/np.linalg.norm(steer(N,g[0])@g[1]) for g in grp]
        eta0=m.pack(ths,als,s2); Y=m.V(eta0); th0=eta0[:8]; sd=np.sqrt(np.diag(sandwich_theta(m,eta0,rhos)[0])/T)
        X=gen_data(np.random.default_rng(int(5e5+r+100*snr)),Y,rhos,s2,T); Yh,s2h,R0=amuse(X,K); Yh=match(Yh,Y)
        th=joint_pencil(Yh,8,Lp); grp_h=assign(Yh,th,N)
        if [g[0].size for g in grp_h]!=[4,4]: bad+=1; continue
        tt=[];aa=[]
        for t,a in grp_h: o=np.argsort(-np.abs(a)); tt.append(t[o]); aa.append(a[o])
        e=m.pack(tt,aa,s2h); _,rc,_=scoring(m,e,R0,maxit=1,record=(1,)); hs,_,_=scoring(m,eta0,R0)
        d=T*(m.loglik(rc[1],R0)-m.loglik(hs,R0)); fail+=d<-10
        for k,v in (('start',e[:8]),('one',rc[1][:8]),('sml',hs[:8])): acc[k].append((ss(np.arcsin(np.sin(v)),th0)-th0)/sd)
        sc.append(np.sqrt(T)*np.max(np.abs(ss(e[:8],th0)-ss(hs[:8],th0)))/np.sqrt(s2))
    out=' | '.join('%s %+.2f dB'%(k,np.median([10*np.log10(np.mean(np.array(acc[k])[i::1]**2)) for i in [0]]) if False else 10*np.log10(np.mean(np.array(acc[k])**2))) for k in acc)
    print('%s L=%d SNR %2d: assignment errors %d/%d, failures %d | MSE/SML-theory (pooled): %s | scaled start err median %.2f'%(mode,Lp,snr,bad,n,fail,out,np.median(sc)))
