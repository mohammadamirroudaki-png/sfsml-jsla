"""Vectorised theory: iid-SML sandwich (theta block) and CRB_X (Whittle, AR(1), real rho)."""
import numpy as np
from w07_core import Model
def dR_stack(m, eta):
    V=m.V(eta); out=[]
    for k,dv in m.dV(eta):
        M=np.outer(dv,V[:,k].conj()); out.append(M+M.conj().T)
    out.append(np.eye(m.N,dtype=complex)); return np.array(out), V
def sandwich_theta(m, eta, rhos):
    dR,V=dR_stack(m,eta); R=V@V.conj().T+eta[m.is2]*np.eye(m.N); Ri=np.linalg.inv(R)
    X=np.einsum('ij,pjk->pik',Ri,dR)                      # Ri dR_p
    F=np.real(np.einsum('pij,qji->pq',X,X))
    B=np.einsum('pij,jk->pik',X,Ri)                       # Ri dR_p Ri
    Om=F.copy()
    for k in range(m.K):
        for l in range(m.K):
            r=rhos[k]*rhos[l]; c=2*r/(1-r)
            a=np.einsum('i,pij,j->p',V[:,l].conj(),B,V[:,k]); b=np.einsum('i,pij,j->p',V[:,k].conj(),B,V[:,l])
            Om+=c*np.real(np.outer(a,b))
    Fi=np.linalg.inv(F); S=Fi@Om@Fi
    return S[:m.D,:m.D], Fi[:m.D,:m.D]
def crb_X(m, eta, rhos, nw=256):
    V=m.V(eta); K=m.K; N=m.N; s2=eta[m.is2]; dR,_=dR_stack(m,eta); src=[k for k,_ in m.dV(eta)]
    P=m.p+K; J=np.zeros((P,P)); w=2*np.pi*(np.arange(nw)+0.5)/nw-np.pi
    VV=np.array([np.outer(V[:,k],V[:,k].conj()) for k in range(K)])
    for om in w:
        den=np.array([1-2*r*np.cos(om)+r*r for r in rhos]); f=np.array([(1-r*r) for r in rhos])/den
        df=np.array([(-2*r*d-(1-r*r)*(2*r-2*np.cos(om)))/d**2 for r,d in zip(rhos,den)])
        S=np.einsum('k,kij->ij',f,VV)+s2*np.eye(N); Si=np.linalg.inv(S)
        dS=np.concatenate([np.array([f[k] for k in src])[:,None,None]*dR[:-1],dR[-1:],df[:,None,None]*VV])
        X=np.einsum('ij,pjk->pik',Si,dS); J+=np.real(np.einsum('pij,qji->pq',X,X))
    return np.linalg.inv(J/nw)[:m.D,:m.D]
