import numpy as np
from lb_core import scenario, steer, gen_data, d2r
from w07_core import Model, sandwich_iid, crb_X
from lb_core import pdml_C
N=16; groups=scenario(N); m=Model(N,[4,4]); rng=np.random.default_rng(0)
ths=[g[0] for g in groups]; als=[g[1] for g in groups]; rhos=(0.7,-0.3)
for snr in (0,10,20,30):
    s2=10**(-snr/10); eta=m.pack(ths,als,s2)
    Y=m.V(eta); X=gen_data(rng,Y,rhos,s2,500); Rh=X@X.conj().T/500
    e2=eta+1e-3*rng.standard_normal(m.p); e2[m.is2]=s2*1.1
    s1,_=m.score_fisher(e2,Rh); sb=m.score_beams(e2,Rh)
    # finite-difference check of the score
    h=1e-6; sfd=np.array([(m.loglik(e2+h*np.eye(m.p)[q],Rh)-m.loglik(e2-h*np.eye(m.p)[q],Rh))/(2*h) for q in range(m.p)])
    Sw,Fi=sandwich_iid(m,eta,rhos); Cx=crb_X(m,eta,rhos,nw=2048)
    pd=[];
    for k in range(2):
        Yo=np.delete(Y,k,axis=1); Ck,_=pdml_C(N,ths[k],als[k]*np.exp(-1j*np.angle(als[k][0])),Yo,s2); pd+=list(np.diag(Ck))
    pd=np.array(pd); sw=np.diag(Sw)[:8]; cx=np.diag(Cx)
    print('SNR %2d: |score - beam form| %.1e  |score - FD| %.1e (rel) | iid-SML/CRB_X worst %.2f dB mean %.2f | PDML/CRB_X worst %.2f mean %.2f | iid-Fisher^-1/CRB_X worst %.2f'%(
        snr,np.abs(s1-sb).max()/np.abs(s1).max(),np.abs(s1-sfd).max()/np.abs(s1).max(),
        10*np.log10(sw/cx).max(),np.mean(10*np.log10(sw/cx)),10*np.log10(pd/cx).max(),np.mean(10*np.log10(pd/cx)),10*np.log10(np.diag(Fi)[:8]/cx).max()))
