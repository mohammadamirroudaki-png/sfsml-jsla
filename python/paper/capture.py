"""Capture stage after SOBI: MP + split/re-split multistart, selected by the PDML residual (no grid)."""
import numpy as np
from lb_core import steer, Pperp
from lb_gen import pdml_gn
from mp07 import mp
def pdml_res(y,Yo,th,N):
    return np.linalg.norm(Pperp(np.hstack([steer(N,th),Yo]))@y)**2
def capture(y,Yo,M,N,ds=(0.3,0.6),steps=8):
    t0=mp(y,M); u0=np.sin(t0); al=np.abs(np.linalg.lstsq(np.hstack([steer(N,t0),Yo]),y,rcond=None)[0][:M])
    starts=[t0]
    for i in range(M):                       # split path i, drop the weakest other path
        j=[q for q in np.argsort(al) if q!=i][0]
        for d in ds:
            u=np.delete(u0,j); u=np.r_[np.delete(u,np.where(np.delete(np.arange(M),j)==i)[0]),u0[i]-d/N,u0[i]+d/N]
            starts.append(np.arcsin(np.clip(u,-1,1)))
    for i in range(M):                       # re-split close pairs around their centre
        for j in range(i+1,M):
            if abs(u0[i]-u0[j])<1.5/N:
                uc=(u0[i]+u0[j])/2
                for d in ds:
                    u=u0.copy(); u[i]=uc-d/N; u[j]=uc+d/N; starts.append(np.arcsin(np.clip(u,-1,1)))
    best=None
    for s in starts:
        g=pdml_gn(y,Yo,s,steps=steps); r=pdml_res(y,Yo,g,N)
        if best is None or r<best[0]: best=(r,g)
    return best[1], len(starts)

def capture_cands(y,Yo,M,N,L=3,ds=(0.3,0.6),steps=8,tol=None):
    """all distinct PDML-GN solutions from MP + split starts, best L by PDML residual."""
    t0=mp(y,M); u0=np.sin(t0); al=np.abs(np.linalg.lstsq(np.hstack([steer(N,t0),Yo]),y,rcond=None)[0][:M])
    starts=[t0]
    for i in (range(M) if M>=2 else []):
        j=[q for q in np.argsort(al) if q!=i][0]; keep=[q for q in range(M) if q not in (i,j)]
        for d in ds: starts.append(np.arcsin(np.clip(np.r_[u0[keep],u0[i]-d/N,u0[i]+d/N],-1,1)))
    for i in range(M):
        for j in range(i+1,M):
            if abs(u0[i]-u0[j])<1.5/N:
                uc=(u0[i]+u0[j])/2
                for d in ds:
                    u=u0.copy(); u[i]=uc-d/N; u[j]=uc+d/N; starts.append(np.arcsin(np.clip(u,-1,1)))
    sols=[]
    for s in starts:
        g=np.sort(np.arcsin(np.sin(pdml_gn(y,Yo,s,steps=steps))))      # physical range [-90,90] deg
        if g.size>1 and np.min(np.diff(np.sin(g)))<0.05/N: continue        # coincident paths: degenerate fit
        r=pdml_res(y,Yo,g,N)
        if all(np.abs(g-q[1]).max()>1e-3 for q in sols): sols.append((r,g))
    sols.sort(key=lambda q:q[0])
    if not sols: return []
    return [q[1] for q in sols[:L]]

def capture_cands_ext(y,Yo,M,N,L=5,ds=(0.15,0.3,0.45,0.6,0.8,1.0),pencils=(4,5,6,7,9,10,11),steps=8):
    """rescue set: several pencil parameters, more split distances; best L distinct PDML solutions."""
    from mp07 import mp as mp_
    sols=[]
    t_list=[mp_(y,M,L=Lp) for Lp in pencils if M<Lp<N-M]+[mp_(y,M)]
    for t0 in t_list:
        u0=np.sin(t0); al=np.abs(np.linalg.lstsq(np.hstack([steer(N,t0),Yo]),y,rcond=None)[0][:M]); starts=[t0]
        for i in (range(M) if M>=2 else []):
            j=[q for q in np.argsort(al) if q!=i][0]; keep=[q for q in range(M) if q not in (i,j)]
            for d in ds: starts.append(np.arcsin(np.clip(np.r_[u0[keep],u0[i]-d/N,u0[i]+d/N],-1,1)))
        for i in range(M):
            for j in range(i+1,M):
                if abs(u0[i]-u0[j])<2.0/N:
                    uc=(u0[i]+u0[j])/2
                    for d in ds: u=u0.copy(); u[i]=uc-d/N; u[j]=uc+d/N; starts.append(np.arcsin(np.clip(u,-1,1)))
        for s in starts:
            g=np.sort(np.arcsin(np.sin(pdml_gn(y,Yo,s,steps=steps))))
            if g.size>1 and np.min(np.diff(np.sin(g)))<0.05/N: continue
            r=pdml_res(y,Yo,g,N)
            if all(np.abs(g-q[1]).max()>1e-3 for q in sols): sols.append((r,g))
    sols.sort(key=lambda q:q[0]); return [q[1] for q in sols[:L]]
