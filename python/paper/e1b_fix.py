# same draws as e1b.py; one-path test (Thm lb(b)) with an ABSOLUTE gain criterion |psi^H a_j|/(||a_s(t0)|| ||a_j||)
import numpy as np
from lb_core import *
rng=np.random.default_rng(11); N=16
wn=0; wa=0; n_n=0; n_a=0
for g in range(200):
    groups=random_geometry(rng)
    Y=np.column_stack([steer(N,th)@al for th,al in groups])
    for k,(th,al) in enumerate(groups):
        Yo=np.delete(Y,k,axis=1); y=Y[:,k]
        for ell in (1,2,4):
            Ns=N-ell
            C=constraints(N,ell,th[2:],double=True,Yother=Yo); Pi=Pi_projector(Ns,C)
            t=lobe_update(th[:2],y,Pi,ell,'GS')
            for j in (2,3):
                oth=[i for i in range(4) if i!=j]
                Pij=Pi_projector(Ns,constraints(N,ell,th[oth],double=True,Yother=Yo))
                du=rng.uniform(-0.9,0.9)/ell; t0=np.arcsin(np.clip(np.sin(th[j])+du,-1,1))
                a0=steer(Ns,t0); psi=Pij@a0; aj=steer(Ns,th[j])
                cg=abs((psi.conj().T@aj)[0,0])/np.linalg.norm(psi)/np.linalg.norm(aj)
                ga=abs((psi.conj().T@aj)[0,0])/np.linalg.norm(a0)/np.linalg.norm(aj)
                t1=lobe_update(np.array([t0]),y,Pij,ell); err=abs(t1[0]-th[j])
                if cg>1e-3: wn=max(wn,err); n_n+=1
                if ga>1e-3: wa=max(wa,err); n_a+=1
print('normalised criterion (as in e1b): %d cases, max err %.2e rad'%(n_n,wn))
print('absolute-gain criterion        : %d cases, max err %.2e rad'%(n_a,wa))
