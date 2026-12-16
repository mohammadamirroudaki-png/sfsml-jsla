"""Closed-form search-free SML: AMUSE (EVD) -> joint FB pencil on all separated signatures (SVD+EVD)
-> least-squares gains and path-to-source assignment -> one SML-monopulse step."""
import numpy as np
from lb_core import steer
def amuse(X,K):
    N,T=X.shape; R0=X@X.conj().T/T; R1=X[:,1:]@X[:,:-1].conj().T/(T-1)
    w,U=np.linalg.eigh(R0); w=w[::-1]; U=U[:,::-1]; s2=w[K:].mean(); Us=U[:,:K]; L=np.sqrt(np.maximum(w[:K]-s2,1e-12))
    W=(Us/L).conj().T; C=W@R1@W.conj().T; _,V=np.linalg.eigh((C+C.conj().T)/2)
    return Us@np.diag(L)@V, s2, R0
def joint_pencil(Yh,D,L):
    N,K=Yh.shape; cols=[]
    for k in range(K):
        for v in (Yh[:,k],np.conj(Yh[::-1,k])):            # forward and backward signatures share the poles
            cols.append(np.array([v[j:j+N-L] for j in range(L+1)]).T)
    H=np.hstack(cols); U=np.linalg.svd(H,full_matrices=False)[0][:,:D]
    z=np.linalg.eigvals(np.linalg.pinv(U[:-1])@U[1:])
    return np.sort(np.arcsin(np.clip(np.angle(z)/np.pi,-1,1)))
def assign(Yh,th,N):
    C=np.linalg.lstsq(steer(N,th),Yh,rcond=None)[0]              # D x K path coefficients of every signature
    lab=np.argmax(np.abs(C)/np.linalg.norm(C,axis=0),axis=1)
    return [(th[lab==k],C[lab==k,k]) for k in range(Yh.shape[1])]
