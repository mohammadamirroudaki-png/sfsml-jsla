import numpy as np, sys, time
from lb_core import *
from lb_final import lower_branch
from lb_gen import pdml_gn, multi_pass
N=16; snr=float(sys.argv[1]); T=1000; runs=int(sys.argv[2]); s2=10**(-snr/10)
groups=scenario(N); Y=np.column_stack([steer(N,th)@al for th,al in groups]); rng=np.random.default_rng(int(900+snr))
E={n:np.full((runs,2,4),np.nan) for n in ('one','fast2','multi','gn')}; SD=np.full((runs,2,4),np.nan); t0=time.time()
srt=lambda v: np.r_[np.sort(v[:2]),v[2:]]
for r in range(runs):
    X=gen_data(rng,Y,(0.7,-0.3),s2,T); Yh,s2h=sobi(X,2); Yh=match(Yh,Y); PYh=Pperp(Yh)
    for k,(th,al) in enumerate(groups):
        y=Yh[:,k]; Yo=np.delete(Yh,k,axis=1)
        f0,f,_,info=lower_branch(y,Yo,th,N,4,s2h,T,complete=False)
        E['one'][r,k]=srt(f0); E['fast2'][r,k]=srt(f)
        E['multi'][r,k]=srt(multi_pass(y,srt(f),N,8,1,PYh))
        g=srt(pdml_gn(y,Yo,srt(f),steps=2)); E['gn'][r,k]=g
        alh=np.linalg.lstsq(steer(N,g),y,rcond=None)[0]; C,gam=pdml_C(N,g,alh,Yo,s2h)
        SD[r,k]=np.sqrt(np.diag(C)/T)
np.savez('e3g_%d.npz'%snr,SD=SD,**E); print('done',snr,'%.0fs'%(time.time()-t0))
