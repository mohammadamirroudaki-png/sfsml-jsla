import numpy as np, sys, time, pickle
from lb_core import steer, gen_data, sobi, match, random_geometry
from w07_core import Model, scoring
from w07_theory import sandwich_theta
from final_chain import final_chain
snr=float(sys.argv[1]); g0,g1,nr=int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]); T=1000
N=16; K=2; rhos=(0.7,-0.3); s2=10**(-snr/10); m=Model(N,[4,4]); res=[]; t0=time.time()
for gi in range(g0,g1):
    grp=random_geometry(np.random.default_rng(1000+gi),far_lo=10,far_hi=20)
    ths=[g[0] for g in grp]; als=[g[1]*np.sqrt(N)/np.linalg.norm(steer(N,g[0])@g[1]) for g in grp]
    eta0=m.pack(ths,als,s2); Y=m.V(eta0); sw=np.diag(sandwich_theta(m,eta0,rhos)[0])
    rng=np.random.default_rng(10**6*int(snr+10)+7919*gi+T); E=[]
    for r in range(nr):
        X=gen_data(rng,Y,rhos,s2,T); Rh=X@X.conj().T/T; Yh,s2h=sobi(X,K); Yh=match(Yh,Y)
        e1,i1=final_chain(m,Yh,s2h,Rh,T,N,rescue=False); e2,info=final_chain(m,Yh,s2h,Rh,T,N) if i1['flag'] else (e1,i1); hs,_,_=scoring(m,eta0,Rh); hc,_,_=scoring(m,e2,Rh)
        E.append(np.r_[e2[:8],hs[:8],T*(m.loglik(e2,Rh)-m.loglik(hs,Rh)),info['flag'],info['rescued'],T*(m.loglik(e1,Rh)-m.loglik(hs,Rh)),hc[:8],T*(m.loglik(hc,Rh)-m.loglik(hs,Rh))])
    res.append(dict(gi=gi,th0=eta0[:8],sw=sw,E=np.array(E)))
pickle.dump(dict(snr=snr,res=res),open('mcres_%g_%d_%d.pkl'%(snr,g0,g1),'wb'))
print('snr %g done %.0f s'%(snr,time.time()-t0))
