"""Uniformity check of Theorem sml-onestep / Corollary sml-start: scaled one-step remainder
r = sqrt(T) * max_i |theta1_i - thetahat_i| / sigma, from the PDML start and from the pencil start (nominal geometry)."""
import numpy as np
from lb_core import scenario, steer, gen_data, sobi, match
from lb_gen import pdml_gn
from w07_core import Model, scoring
from mp07 import mp
N=16; K=2; g=scenario(N); m=Model(N,[4,4]); rhos=(0.7,-0.3); T=1000
ths=[x[0] for x in g]; als=[x[1] for x in g]
def start(Yh,s2h,refine):
    tt,aa=[],[]
    for k in range(K):
        y=Yh[:,k]; Yo=np.delete(Yh,k,axis=1); t=mp(y,4)
        if refine: t=pdml_gn(y,Yo,t,steps=8)
        a=np.linalg.lstsq(np.hstack([steer(N,t),Yo]),y,rcond=None)[0][:4]; o=np.argsort(-np.abs(a)); tt.append(t[o]); aa.append(a[o])
    return m.pack(tt,aa,s2h)
def sorted_th(e):
    return np.concatenate([np.sort(e[m.ith[k]]) for k in range(K)])
for snr in (10,20,30,40,50):
    s2=10**(-snr/10); eta0=m.pack(ths,als,s2); Y=m.V(eta0); rng=np.random.default_rng(500+snr); r={'PDML':[],'MP':[]}; s0={'PDML':[],'MP':[]}
    for run in range(60):
        X=gen_data(rng,Y,rhos,s2,T); Rh=X@X.conj().T/T; Yh,s2h=sobi(X,K); Yh=match(Yh,Y)
        eh,_,_=scoring(m,eta0,Rh,maxit=50,tol=1e-12); th_hat=sorted_th(eh)
        for lab,ref in (('PDML',True),('MP',False)):
            e=start(Yh,s2h,ref); _,rc,_=scoring(m,e,Rh,maxit=1,record=(1,))
            r[lab].append(np.sqrt(T)*np.max(np.abs(sorted_th(rc[1])-th_hat))/np.sqrt(s2))
            s0[lab].append(np.sqrt(T)*np.max(np.abs(sorted_th(e)-th_hat))/np.sqrt(s2))
    print('SNR %2d dB: scaled start error median PDML %.2f | MP %.2f   ;   scaled one-step remainder median PDML %.4f | MP %.3f'%(
        snr,np.median(s0['PDML']),np.median(s0['MP']),np.median(r['PDML']),np.median(r['MP'])))
