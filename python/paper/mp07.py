import numpy as np
def mp(y, M, L=None, fb=True):
    """single-snapshot (forward-backward) matrix pencil on a ULA vector; returns M angles (rad, sorted)."""
    N=y.size; L=N//2 if L is None else L
    H=np.array([y[i:i+L+1] for i in range(N-L)])
    if fb: H=np.vstack([H,np.array([np.conj(y[::-1][i:i+L+1]) for i in range(N-L)])])
    _,_,Vh=np.linalg.svd(H); W=Vh[:M].T            # rows of Vh = conj of right singular vectors -> W spans Z_R
    z=np.linalg.eigvals(np.linalg.pinv(W[:-1])@W[1:])
    return np.sort(np.arcsin(np.clip(np.angle(z)/np.pi,-1,1)))
