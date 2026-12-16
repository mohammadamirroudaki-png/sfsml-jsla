"""E1: exactness, one-step convergence, Jacobian closed form, GS = Jacobi^2, cross-lobe coupling, error functionals."""
import numpy as np
from lb_core import *
rng=np.random.default_rng(11)
out=open('e1_checks.log','w')
def log(*a):
    s=' '.join(str(x) for x in a); print(s); out.write(s+'\n')
N=16; worst={'fp':0,'onestep':0,'jac':0,'gs':0,'cross':0,'cross2':0,'D':0}
n_geo=200; ells=(1,2,4)
for g in range(n_geo):
    groups=random_geometry(rng)
    Y=np.column_stack([steer(N,th)@al for th,al in groups])
    for k,(th,al) in enumerate(groups):
        Yo=np.delete(Y,k,axis=1); y=Y[:,k]
        for ell in ells:
            # lobe = near pair, out = far paths (exact double nulls at TRUE far angles + other-group nulls)
            C=constraints(N,ell,th[2:],double=True,Yother=Yo); Pi=Pi_projector(N-ell,C)
            t=lobe_update(th[:2],y,Pi,ell,'GS'); worst['fp']=max(worst['fp'],np.abs(t-th[:2]).max()/d2r)
            # single-path lobe (far path 3): nulls on the 3 other paths
            for j in (2,3):
                oth=[i for i in range(4) if i!=j]
                Cj=constraints(N,ell,th[oth],double=True,Yother=Yo); Pij=Pi_projector(N-ell,Cj)
                du=rng.uniform(-0.9,0.9)/ell
                t0=np.arcsin(np.clip(np.sin(th[j])+du,-1,1))
                if abs(steer(N-ell,th[j]).conj().T@Pij@steer(N-ell,th[j]))[0,0]<1e-6: continue
                t1=lobe_update(np.array([t0]),y,Pij,ell)
                worst['onestep']=max(worst['onestep'],abs(t1[0]-th[j])/d2r)
            # Jacobian: closed form vs finite differences (Jacobi map)
            Jc=jacobian_cf(th[:2],al[:2],Pi,ell); h=1e-7; Jf=np.zeros((2,2))
            for j in range(2):
                e=np.zeros(2); e[j]=h
                Jf[:,j]=(lobe_update(th[:2]+e,y,Pi,ell,'J')-lobe_update(th[:2]-e,y,Pi,ell,'J'))/(2*h)
            worst['jac']=max(worst['jac'],np.abs(Jc-Jf).max()/max(1e-12,np.abs(Jf).max()))
            rJ=max(abs(np.linalg.eigvals(Jc))); rG=max(abs(np.linalg.eigvals(gs_matrix(Jc))))
            worst['gs']=max(worst['gs'],abs(rG-rJ**2))
            # cross-lobe coupling with SIMPLE nulls that follow the far estimates (no other-group nulls; noise-free)
            def Pi_simple(thf): return Pi_projector(N-ell,constraints(N,ell,thf,double=False))
            def Pi_double(thf): return Pi_projector(N-ell,constraints(N,ell,thf,double=True))
            Xc=cross_cf(th[:2],al[:2],th[2:],al[2:],Pi_simple(th[2:]),ell); Xf=np.zeros((2,2)); Xd=np.zeros((2,2))
            for f in range(2):
                e=np.zeros(2); e[f]=1e-6
                Xf[:,f]=(lobe_update(th[:2],y,Pi_simple(th[2:]+e),ell,'J')-lobe_update(th[:2],y,Pi_simple(th[2:]-e),ell,'J'))/(2e-6)
                Xd[:,f]=(lobe_update(th[:2],y,Pi_double(th[2:]+e),ell,'J')-lobe_update(th[:2],y,Pi_double(th[2:]-e),ell,'J'))/(2e-6)
            worst['cross']=max(worst['cross'],np.abs(Xc-Xf).max()/max(1e-12,np.abs(Xf).max()))
            worst['cross2']=max(worst['cross2'],np.abs(Xd).max())
            # error functionals D vs finite differences w.r.t. the data (Jacobi map at the truth)
            D=error_functionals(N,th[:2],al[:2],Pi,ell); hx=1e-7; Df=np.zeros((2,2*N))
            for m_ in range(2*N):
                d=np.zeros(N,complex); d[m_%N]=hx*(1 if m_<N else 1j)
                Df[:,m_]=(lobe_update(th[:2],y+d,Pi,ell,'J')-lobe_update(th[:2],y-d,Pi,ell,'J'))/(2*hx)
            Dc=np.hstack([np.imag(D.conj().T@np.eye(N)), np.imag(D.conj().T@(1j*np.eye(N)))])
            worst['D']=max(worst['D'],np.abs(Dc-Df).max()/np.abs(Df).max())
log('E1 over %d random geometries x 2 groups x ell in %s (N=16):'%(n_geo,ells))
log('  noise-free fixed point, max |error| (deg)            : %.2e'%worst['fp'])
log('  single-path lobe, one update from |du|<0.9/ell (deg) : %.2e'%worst['onestep'])
log('  Jacobian closed form vs finite diff (rel)            : %.2e'%worst['jac'])
log('  |rho(GS) - rho(Jacobi)^2| (m=2)                      : %.2e'%worst['gs'])
log('  cross-lobe coupling, simple nulls: closed vs FD (rel): %.2e'%worst['cross'])
log('  cross-lobe coupling, double nulls: max |FD|          : %.2e'%worst['cross2'])
log('  error functionals D vs finite diff (rel)             : %.2e'%worst['D'])
