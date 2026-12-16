"""Full chain with ESTIMATED path counts (order_sel) + baselines. mode nom: nominal geometry; mode rand: random geometries.
Stores per run: order ok, errors (sorted within group) of proposed (2 SML steps), SOBI+MP, FB-SS ESPRIT, truth-started SML, T*dl."""
import numpy as np, sys, time, pickle
from scipy.optimize import linear_sum_assignment
from lb_core import scenario, steer, gen_data, sobi, match, random_geometry
from w07_core import Model, scoring
from mp07 import mp
from order_sel import select_order
from final_chain import final_chain
mode=sys.argv[1]; snr=float(sys.argv[2]); n=int(sys.argv[3]); T=1000; N=16; K=2; rhos=(0.7,-0.3); s2=10**(-snr/10)
def fbss(Rh,D,Ls=10):
    ns=N-Ls+1; Rf=sum(Rh[i:i+Ls,i:i+Ls] for i in range(ns))/ns; J=np.eye(Ls)[::-1]
    w,U=np.linalg.eigh((Rf+J@Rf.conj()@J)/2); Es=U[:,-D:]
    return np.arcsin(np.clip(np.angle(np.linalg.eigvals(np.linalg.pinv(Es[:-1])@Es[1:]))/np.pi,-1,1))
def ss(v,th0):
    out=np.empty_like(v)
    for k in range(2):
        idx=np.arange(4*k,4*k+4); o=np.argsort(th0[idx]); out[idx[o]]=np.sort(v[idx])
    return out
res=[]; t0=time.time(); m4=Model(N,[4,4])
for r in range(n):
    if mode=='nom': grp=scenario(N); rng=np.random.default_rng(int(4e5+r+1000*snr))
    else: gi=r%60; grp=random_geometry(np.random.default_rng(1000+gi),far_lo=10,far_hi=20); rng=np.random.default_rng(int(7e5+r+1000*snr))
    ths=[g[0] for g in grp]; als=[g[1]*np.sqrt(N)/np.linalg.norm(steer(N,g[0])@g[1]) for g in grp]
    eta0=m4.pack(ths,als,s2); Y=m4.V(eta0); th0=eta0[:8]
    X=gen_data(rng,Y,rhos,s2,T); Rh=X@X.conj().T/T; Yh,s2h=sobi(X,K); Yh=match(Yh,Y)
    Mh=[select_order(Yh[:,k],np.delete(Yh,k,axis=1),s2h,T,N,K)[0] for k in range(K)]
    hs,_,_=scoring(m4,eta0,Rh); mpb=np.concatenate([mp(Yh[:,k],4) for k in range(K)])
    f=fbss(Rh,8); ri,ci=linear_sum_assignment(np.abs(th0[:,None]-f[None,:]))
    rec=dict(Mh=Mh,th0=th0,sml=ss(np.arcsin(np.sin(hs[:8])),th0)-th0,mp=ss(np.arcsin(np.sin(mpb)),th0)-th0,fbss=f[ci]-th0,gi=(r%60 if mode!='nom' else 0))
    if Mh==[4,4]:
        e2,info=final_chain(m4,Yh,s2h,Rh,T,N); rec.update(prop=ss(np.arcsin(np.sin(e2[:8])),th0)-th0,dl=T*(m4.loglik(e2,Rh)-m4.loglik(hs,Rh)))
    res.append(rec)
pickle.dump(res,open('fig_%s_%g.pkl'%(mode,snr),'wb')); print('%s %g: %d runs %.0f s'%(mode,snr,n,time.time()-t0))
