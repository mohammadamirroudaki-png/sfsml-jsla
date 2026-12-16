import numpy as np, itertools
from lb_core import steer
from w07_core import scoring
def joint_select(m,Yh,s2h,Rh,cands,N,pre_steps=2):
    """combine per-group candidates, take pre_steps SML-monopulse steps from each combination,
    keep the combination with the largest iid-SML likelihood (the 'small SML check')."""
    K=Yh.shape[1]; best=None
    for combo in itertools.product(*cands):
        tt,aa=[],[]
        for k,g in enumerate(combo):
            Yo=np.delete(Yh,k,axis=1); a=np.linalg.lstsq(np.hstack([steer(N,g),Yo]),Yh[:,k],rcond=None)[0][:g.size]
            o=np.argsort(-np.abs(a)); tt.append(g[o]); aa.append(a[o])
        e=m.pack(tt,aa,s2h); _,rc,_=scoring(m,e,Rh,maxit=pre_steps,record=(pre_steps,)); L=m.loglik(rc[pre_steps],Rh)
        if best is None or L>best[0]: best=(L,rc[pre_steps],e)
    return best

def joint_select_margin(m,Yh,s2h,Rh,cands,N,pre_steps=2,kappa=10.0,T=1000):
    """default = combination of the best PDML candidate of every group; switch to another combination only if
    2T*(l_combo - l_default) > kappa (protects against noise-level likelihood differences)."""
    res=[]
    for combo in itertools.product(*[range(len(c)) for c in cands]):
        tt,aa=[],[]
        for k,ci in enumerate(combo):
            g=cands[k][ci]; Yo=np.delete(Yh,k,axis=1); a=np.linalg.lstsq(np.hstack([steer(N,g),Yo]),Yh[:,k],rcond=None)[0][:g.size]
            o=np.argsort(-np.abs(a)); tt.append(g[o]); aa.append(a[o])
        e=m.pack(tt,aa,s2h); _,rc,_=scoring(m,e,Rh,maxit=pre_steps,record=(pre_steps,)); res.append((m.loglik(rc[pre_steps],Rh),rc[pre_steps],combo))
    Ld=res[0][0]; best=max(res,key=lambda q:q[0])
    return best if 2*T*(best[0]-Ld)>kappa else res[0]
