"""Model-order selection per source: nested residual test on the PDML fit (work-06 statistic),
e(M) = 2T ||P^perp_[A(th_M), Yhat_-k] yhat_k||^2 / (s2h * gam_hat), accept the smallest M with e(M) < chi2_{2(N-M-K+1)} quantile."""
import numpy as np
from scipy.stats import chi2
from lb_core import Pperp
from capture import capture_cands, pdml_res
def select_order(y,Yo,s2h,T,N,K,Mmax=6,alpha=1e-3):
    gam=1+s2h/np.linalg.norm(Pperp(Yo)@y)**2; es=[]
    for M in range(1,Mmax+1):
        cc=capture_cands(y,Yo,M,N,L=1)
        if not cc: es.append(np.inf); continue          # only degenerate fits at this order
        th=cc[0]; e=2*T*pdml_res(y,Yo,th,N)/(s2h*gam); es.append(e)
        if e<chi2.ppf(1-alpha,2*(N-M-K+1)): return M,th,es
    return Mmax,th,es
