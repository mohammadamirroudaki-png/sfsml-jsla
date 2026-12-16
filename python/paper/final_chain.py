import numpy as np
from scipy.stats import chi2
from capture import capture_cands, capture_cands_ext
from sml_select import joint_select_margin, joint_select
def lr_stat(m,eta,Rh,T):
    R=m.R(eta); N=R.shape[0]
    return 2*T*(np.linalg.slogdet(R)[1]-np.linalg.slogdet(Rh)[1]+np.real(np.trace(np.linalg.solve(R,Rh)))-N)
def final_chain(m,Yh,s2h,Rh,T,N,alpha=1e-3,rescue=True,kappa=10.0):
    K=Yh.shape[1]; Ms=m.Ms
    cands=[capture_cands(Yh[:,k],np.delete(Yh,k,axis=1),Ms[k],N) for k in range(K)]
    from mp07 import mp
    cands=[c if c else [np.sort(mp(Yh[:,k],Ms[k]))] for k,c in enumerate(cands)]
    L,e2,_=joint_select_margin(m,Yh,s2h,Rh,cands,N,T=T)
    q=chi2.ppf(1-alpha,N*N-m.p); lr=lr_stat(m,e2,Rh,T); info={'lr':lr,'flag':lr>q,'rescued':False}
    if rescue and lr>q:
        ce=[capture_cands_ext(Yh[:,k],np.delete(Yh,k,axis=1),Ms[k],N) or cands[k] for k in range(K)]
        L2,e3,_=joint_select(m,Yh,s2h,Rh,ce,N)
        if 2*T*(L2-L)>kappa: e2=e3; L=L2; info['rescued']=True
        info['lr2']=lr_stat(m,e2,Rh,T)
    return e2,info
