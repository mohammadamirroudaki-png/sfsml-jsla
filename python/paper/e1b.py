import numpy as np
from lb_core import *
rng=np.random.default_rng(11); N=16
w_one=0; w_one_ok=0; n_one=0; n_skip=0; w_jac=0; fp=[]
for g in range(200):
    groups=random_geometry(rng)
    Y=np.column_stack([steer(N,th)@al for th,al in groups])
    for k,(th,al) in enumerate(groups):
        Yo=np.delete(Y,k,axis=1); y=Y[:,k]
        for ell in (1,2,4):
            Ns=N-ell
            C=constraints(N,ell,th[2:],double=True,Yother=Yo); Pi=Pi_projector(Ns,C)
            A=steer(Ns,th[:2]); G=A.conj().T@Pi@A
            t=lobe_update(th[:2],y,Pi,ell,'GS'); fp.append((np.abs(t-th[:2]).max(),np.linalg.cond(G)))
            for j in (2,3):
                oth=[i for i in range(4) if i!=j]
                Pij=Pi_projector(Ns,constraints(N,ell,th[oth],double=True,Yother=Yo))
                du=rng.uniform(-0.9,0.9)/ell; t0=np.arcsin(np.clip(np.sin(th[j])+du,-1,1))
                psi=Pij@steer(Ns,t0); aj=steer(Ns,th[j])
                cg=abs((psi.conj().T@aj)[0,0])/np.linalg.norm(psi)/np.linalg.norm(aj)
                t1=lobe_update(np.array([t0]),y,Pij,ell); err=abs(t1[0]-th[j])/d2r
                if cg>1e-3: w_one_ok=max(w_one_ok,err); n_one+=1
                else: n_skip+=1
            # Jacobian with Richardson-extrapolated central differences
            Jc=jacobian_cf(th[:2],al[:2],Pi,ell)
            def fd(h):
                Jf=np.zeros((2,2))
                for j in range(2):
                    e=np.zeros(2); e[j]=h
                    Jf[:,j]=(lobe_update(th[:2]+e,y,Pi,ell,'J')-lobe_update(th[:2]-e,y,Pi,ell,'J'))/(2*h)
                return Jf
            Jr=(4*fd(1e-5)-fd(2e-5))/3
            w_jac=max(w_jac,np.abs(Jc-Jr).max()/max(1e-12,np.abs(Jr).max()))
fp=np.array(fp)
print('fixed point: max err %.1e rad; err/(cond(G)*eps) max %.2f'%(fp[:,0].max(), (fp[:,0]/(fp[:,1]*2.2e-16)).max()))
print('single-path one-step: %d cases with cross-gain>1e-3, max err %.2e deg; %d cases skipped (window steered to a null of the true path)'%(n_one,w_one_ok,n_skip))
print('Jacobian closed form vs Richardson FD (rel): %.2e'%w_jac)
