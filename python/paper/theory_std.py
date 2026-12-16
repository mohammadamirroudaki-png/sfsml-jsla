import numpy as np
from lb_core import *
from lb_gen import weights, cov, cons
N=16; groups=scenario(N); Y=np.column_stack([steer(N,th)@al for th,al in groups]); PY=Pperp(Y)
res={}
for k,(th,al) in enumerate(groups):
    Yo=np.delete(Y,k,axis=1)
    C1,g1=pdml_C(N,th,al,Yo,1.0); base=np.diag(C1)/g1        # = H^{-1}/2 per unit sigma^2*gamma
    two=np.zeros(4); mul=np.zeros(4)
    for L in ([0,1],[2],[3]):
        L=np.array(L); o=np.setdiff1d(np.arange(4),L)
        # two subarrays, ell=4, double nulls, noise part only
        Pi=Pi_projector(12,cons(12,th[o])); W=[np.array([1.0])]*L.size
        S,_=cov(th[L],al[L],Pi,4,12,N,W,PY); two[L]=np.diag(S)
        Pi=Pi_projector(8,cons(8,th[o])); W=weights(th[L],Pi,1,8,N,PY,None)
        S,_=cov(th[L],al[L],Pi,1,8,N,W,PY); mul[L]=np.diag(S)
    res[k]=(base,two,mul)
    print('g%d noise-only loss vs PDML (dB): two-subarray ell=4 %s | multi Ns=8 ell=1 %s'%(k+1,np.round(10*np.log10(two/base),1),np.round(10*np.log10(mul/base),1)))
np.save('theory_std.npy',res,allow_pickle=True)
