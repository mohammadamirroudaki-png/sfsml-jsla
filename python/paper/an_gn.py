import numpy as np
from lb_core import scenario, steer, pdml_C, d2r
N=16; T=1000; groups=scenario(N); Y=np.column_stack([steer(N,th)@al for th,al in groups]); tt=np.array([g[0] for g in groups])
for snr in (10,20,30):
    d=np.load('e3h_%d_8.npz'%snr); s2=10**(-snr/10)
    sd=np.array([np.sqrt(np.diag(pdml_C(N,th,al,np.delete(Y,k,axis=1),s2)[0])/T) for k,(th,al) in enumerate(groups)])
    e=d['gn']-tt[None]; ok=np.all(np.abs(e)<5*d2r,axis=2)
    r=np.sqrt(np.nanmean(np.where(ok[...,None],e,np.nan)**2,axis=0))
    cv=[np.mean((np.abs(e)<=3*d['SD'])[:,k][ok[:,k]]) for k in (0,1)]
    print('SNR %d: GN(8) MSE/PDML dB g1 %s g2 %s | fails %d | coverage +-3sigma0 g1 %.4f g2 %.4f'%(snr,np.round(10*np.log10(r[0]**2/sd[0]**2),1),np.round(10*np.log10(r[1]**2/sd[1]**2),1),(~ok).sum(),cv[0],cv[1]))
