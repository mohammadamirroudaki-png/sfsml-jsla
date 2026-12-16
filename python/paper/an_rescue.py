import numpy as np, pickle, glob
from lb_core import d2r
def ss(v,th0):
    out=np.empty_like(v)
    for k in range(2):
        idx=np.arange(4*k,4*k+4); o=np.argsort(th0[idx]); out[...,idx[o]]=np.sort(v[...,idx],axis=-1)
    return out
rows=[]
for snr in (0,10,20,30):
    fs=sorted(glob.glob('mcres_%d_*.pkl'%snr))
    if not fs: continue
    res=sum([pickle.load(open(f,'rb'))['res'] for f in fs],[])
    n=f0=f1=fc=bet=fl=rs=0; r=[]; sep=[]
    for g in res:
        th0=g['th0']; sd=np.sqrt(g['sw']/1000); E=g['E']; d1=E[:,16]; flag=E[:,17]>0; resc=E[:,18]>0; d0=E[:,19]; dc=E[:,28]
        n+=len(d1); f0+=(d0<-10).sum(); f1+=(d1<-10).sum(); fc+=(dc<-10).sum(); bet+=(d1>10).sum(); fl+=flag.sum(); rs+=resc.sum()
        e=ss(E[:,:8],th0)-th0; ok=~(d1<-10)
        if ok.sum()>=3: r.append(np.mean(10*np.log10(np.mean(e[ok]**2,0)/sd**2)))
        sw_in=min(np.min(np.diff(np.sort(th0[:4]))),np.min(np.diff(np.sort(th0[4:]))))/d2r; sx=np.min(np.abs(th0[:4,None]-th0[None,4:]))/d2r
        sep.append((sw_in,sx,(d1<-10).mean(),r[-1] if ok.sum()>=3 else np.nan))
    sep=np.array(sep); wp=(sep[:,0]>=1.5)&(sep[:,1]>=1.0)
    print('SNR %2d: n %d | failure without rescue %.1f%% -> with LR-triggered rescue %.1f%% (converged: %.1f%%) | better than truth-SML %.1f%% | LR alarms %.1f%%, rescued %d | MSE median %.2f, 90%% %.2f dB'%(
        snr,n,100*f0/n,100*f1/n,100*fc/n,100*bet/n,100*fl/n,rs,np.median(r),np.percentile(r,90)))
    print('        well-posed geometries (within-group sep >=1.5 deg, cross >=1 deg): %d of %d | failure %.1f%% | MSE median %.2f, 90%% %.2f dB'%(
        wp.sum(),len(sep),100*np.mean(sep[wp,2]),np.nanmedian(sep[wp,3]),np.nanpercentile(sep[wp,3],90)))
