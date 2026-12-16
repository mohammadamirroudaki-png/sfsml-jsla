import numpy as np, pickle, glob
from lb_core import scenario
from w07_core import Model
from w07_theory import sandwich_theta
m=Model(16,[4,4]); g=scenario(16)
def ss(v,th0):
    out=np.empty_like(v)
    for k in range(2):
        idx=np.arange(4*k,4*k+4); o=np.argsort(th0[idx]); out[...,idx[o]]=np.sort(v[...,idx],axis=-1)
    return out
for f in sorted(glob.glob('mcT_*.pkl'),key=lambda f:(float(f.split('_')[1]),int(f.split('_')[2].split('.')[0]))):
    d=pickle.load(open(f,'rb')); snr,T,th0,O=d['snr'],d['T'],d['th0'],d['out']
    eta0=m.pack([x[0] for x in g],[x[1] for x in g],10**(-snr/10)); sd=np.sqrt(np.diag(sandwich_theta(m,eta0,(0.7,-0.3))[0])/T)
    e=[ss(O[:,i,:],th0)-th0 for i in range(5)]       # start(PDML), 1 step, 2 steps, converged, SML(truth)
    ok=(np.abs(e[4])/sd).max(1)<10
    r=[np.mean(10*np.log10(np.mean(x[ok]**2,0)/sd**2)) for x in e]
    same=np.mean((np.abs(e[3]-e[4])/sd).max(1)<0.05)
    print('SNR %2g T %4d: n %d | MSE/iid-SML theory (mean dB): PDML start %+.2f | 1 step %+.2f | 2 steps %+.2f | converged %+.2f | SML(truth) %+.2f | converged==SML %.1f%%'%(snr,T,ok.sum(),*r,100*same))
