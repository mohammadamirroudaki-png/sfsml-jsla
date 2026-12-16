import numpy as np
from lb_core import steer, scenario, random_geometry, Pperp, Pi_projector, constraints, pdml_C, d2r
from lb_gen import *
rng=np.random.default_rng(3); N=16; w={'fp':0,'jac':0,'D':0}
for g in range(40):
    grp=random_geometry(rng,far_lo=10,far_hi=20); Y=np.column_stack([steer(N,th)@al for th,al in grp]); PY=Pperp(Y)
    for k,(th,al) in enumerate(grp):
        Yo=np.delete(Y,k,axis=1); y=Y[:,k]
        for Ns,ell in ((8,1),(10,2)):
            Pi=Pi_projector(Ns,cons(Ns,th[2:])); W=weights(th[:2],Pi,ell,Ns,N,PY,Yo)
            F,_=gmap(th[:2],y,Pi,ell,Ns,W); w['fp']=max(w['fp'],np.abs(F-th[:2]).max())
            Jc=jac_cf(th[:2],al[:2],Pi,ell,Ns,W); Jf=np.zeros((2,2))
            for j in range(2):
                e=np.zeros(2); e[j]=1e-6
                fp_=lambda t: gmap(t,y,Pi,ell,Ns,weights(t,Pi,ell,Ns,N,PY,Yo))[0]
                Jf[:,j]=(fp_(th[:2]+e)-fp_(th[:2]-e))/2e-6
            w['jac']=max(w['jac'],np.abs(Jc-Jf).max()/max(1e-9,np.abs(Jf).max()))
            D=Dfun(th[:2],al[:2],Pi,ell,Ns,N,W); Df=np.zeros((2,2*N))
            for q in range(2*N):
                d=np.zeros(N,complex); d[q%N]=1e-7*(1 if q<N else 1j)
                Df[:,q]=(gmap(th[:2],y+d,Pi,ell,Ns,W)[0]-gmap(th[:2],y-d,Pi,ell,Ns,W)[0])/2e-7
            Dc=np.hstack([np.imag(D.conj().T),np.imag(1j*D.conj().T)])
            w['D']=max(w['D'],np.abs(Dc-Df).max()/np.abs(Df).max())
print('general N_B checks (40 geometries x 2 groups x 2 designs): fixed point %.1e rad | J (weights recomputed) vs FD %.1e rel | D vs FD %.1e rel'%(w['fp'],w['jac'],w['D']))
# efficiency on the nominal scenario: complete = double nulls + leakage-annihilating BLUE weights
groups=scenario(N); Y=np.column_stack([steer(N,th)@al for th,al in groups]); PY=Pperp(Y)
for Ns,ell in ((7,1),(8,1),(9,1),(10,1),(11,1),(12,1),(8,2),(10,2),(12,4)):
    row=[]
    for k,(th,al) in enumerate(groups):
        Yo=np.delete(Y,k,axis=1); y=Y[:,k]; Ck,gam=pdml_C(N,th,al,Yo,1.0); Hi=Ck/(gam/2)
        NB=nb_of(N,Ns,ell); out=[]
        Pi=Pi_projector(Ns,cons(Ns,th[2:]))
        Nu=Yo if NB>=4 else None
        W=weights(th[:2],Pi,ell,Ns,N,PY,Nu); S,J=cov(th[:2],al[:2],Pi,ell,Ns,N,W,PY)
        out+=list(np.diag(S)/(0.5*np.diag(Hi)[:2]))
        for j in (2,3):
            o=[i for i in range(4) if i!=j]
            if Ns<8: out.append(np.nan); continue
            Pj=Pi_projector(Ns,cons(Ns,th[o])); Wj=weights(th[j:j+1],Pj,ell,Ns,N,PY,Nu)
            Sj,_=cov(th[j:j+1],al[j:j+1],Pj,ell,Ns,N,Wj,PY); out.append(Sj[0,0]/(0.5*Hi[j,j]))
        row.append('g%d %s rho %.2f'%(k+1,np.round(10*np.log10(out),1),abs(J[0,1]*J[1,0])))
    print('Ns=%2d ell=%d NB=%d %s:'%(Ns,ell,nb_of(N,Ns,ell),'leak-free' if nb_of(N,Ns,ell)>=4 else 'NO leak constr'),' | '.join(row))
