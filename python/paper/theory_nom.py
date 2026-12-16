import numpy as np
from lb_core import *
N=16; ell=4; Ns=N-ell; groups=scenario(N); Y=np.column_stack([steer(N,th)@al for th,al in groups])
for k,(th,al) in enumerate(groups):
    Yo=np.delete(Y,k,axis=1)
    Ck,gam=pdml_C(N,th,al,Yo,1.0)            # sigma^2=1 -> scale-free; gamma at sigma^2=1 not used for ratios
    H=Ck/(gam/2)                              # = H_k^{-1}
    Pn=Pi_projector(Ns,constraints(N,ell,th[2:],double=True,Yother=Yo))
    J=jacobian_cf(th[:2],al[:2],Pn,ell)
    Sn=lb_cov(N,th[:2],al[:2],Pn,ell,np.eye(N))          # covariance per unit sigma^2*gamma (x T)
    eta=list(np.diag(Sn)/(0.5*np.diag(H)[:2]))
    for j in (2,3):
        out=[i for i in range(4) if i!=j]
        Pj=Pi_projector(Ns,constraints(N,ell,th[out],double=True,Yother=Yo))
        eta.append(lb_cov(N,th[j:j+1],al[j:j+1],Pj,ell,np.eye(N))[0,0]/(0.5*H[j,j]))
    print('g%d: c12=%.3f c21=%.3f c12c21=%.3f | eta (complete LB / PDML) = %s dB'%(k+1,J[0,1],J[1,0],J[0,1]*J[1,0],np.round(10*np.log10(eta),2)))
    for snr in (10,20,30):
        s2=10**(-snr/10); C,g=pdml_C(N,th,al,Yo,s2)
        print('   SNR %d dB: PDML std (deg, T=1000) %s'%(snr,np.round(np.sqrt(np.diag(C)/1000)/d2r,4)))
