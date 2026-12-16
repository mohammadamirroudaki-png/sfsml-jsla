import numpy as np
from lb_core import scenario, steer, Pperp, pdml_C, d2r
N=16; T=1000; groups=scenario(N); Y=np.column_stack([steer(N,th)@al for th,al in groups]); th_true=np.array([g[0] for g in groups])
for snr in (10,20,30):
    d=np.load('e3g_%d.npz'%snr); s2=10**(-snr/10)
    sd_p=np.array([np.sqrt(np.diag(pdml_C(N,th,al,np.delete(Y,k,axis=1),s2)[0])/T) for k,(th,al) in enumerate(groups)])
    out=[]
    for nm in ('one','fast2','multi','gn'):
        e=d[nm]-th_true[None]; ok=np.all(np.isfinite(e),axis=2)&(np.abs(e).max(axis=2)<5*d2r)
        rmse=np.sqrt(np.nanmean(np.where(ok[...,None],e,np.nan)**2,axis=0))
        out.append('%s %s (fail %d)'%(nm,np.round(10*np.log10(rmse**2/sd_p**2),1).ravel().tolist(),(~ok).sum()))
    eg=d['gn']-th_true[None]; cov=np.nanmean(np.abs(eg)<=3*d['SD'])
    print('SNR %d dB: MSE/PDML (dB) [g1 a1..a4, g2 a1..a4]:'%snr); [print('   ',o) for o in out]
    print('    coverage of theta0 +- 3 sigma0 (GN, plug-in sigma0 = PDML formula): %.4f'%cov)
