import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from lb_core import scenario, steer, gen_data, sobi, match, pdml_C
from lb_gen import pdml_gn
from w07_core import Model
from w07_theory import sandwich_theta, crb_X
N=16; K=2; T=1000; rhos=(0.7,-0.3); m=Model(N,[4,4]); g=scenario(N); ths=[x[0] for x in g]; als=[x[1] for x in g]
def theory(snr):
    s2=10**(-snr/10); eta=m.pack(ths,als,s2); Y=m.V(eta)
    cx=np.diag(crb_X(m,eta,rhos)); sw=np.diag(sandwich_theta(m,eta,rhos)[0])
    pd=np.concatenate([np.diag(pdml_C(N,ths[k],als[k],np.delete(Y,k,axis=1),s2)[0]) for k in range(K)])
    return cx,sw,pd,Y
sg=np.arange(-10,41,2.5); A=np.array([[np.max(10*np.log10(p/c)),np.max(10*np.log10(s/c)),np.max(10*np.log10(p/s))] for c,s,p,_ in map(theory,sg)])
sm=np.arange(-5,31,5); B=[]; rng=np.random.default_rng(2026)
for snr in sm:
    cx,sw,pd,Y=theory(snr); s2=10**(-snr/10); E=[]
    for r in range(300):
        X=gen_data(rng,Y,rhos,s2,T); Yh,_=sobi(X,K); Yh=match(Yh,Y)
        E.append(np.concatenate([pdml_gn(Yh[:,k],np.delete(Yh,k,axis=1),ths[k],steps=8)-ths[k] for k in range(K)]))
    E=np.array(E); ok=np.max(np.abs(E)/np.sqrt(pd/T),1)<10
    B.append([np.mean(10*np.log10(pd/cx)),np.mean(10*np.log10(sw/cx)),np.mean(10*np.log10(np.mean(E[ok]**2,0)/(cx/T)))])
B=np.array(B)
fig,ax=plt.subplots(1,2,figsize=(7.1,2.5))
ax[0].plot(sg,A[:,0],'k-',label='SOBI+PDML / CRB$_X$'); ax[0].plot(sg,A[:,1],'k--',label='iid-SML / CRB$_X$'); ax[0].plot(sg,A[:,2],'k:',label='SOBI+PDML / iid-SML')
ax[0].set_yscale('log'); ax[0].set_xlabel('SNR (dB)',fontsize=8); ax[0].set_ylabel('worst-angle loss (dB)',fontsize=8); ax[0].set_title('(a)',fontsize=8)
ax[1].plot(sm,B[:,0],'k-',label='SOBI+PDML, theory'); ax[1].plot(sm,B[:,1],'k--',label='iid-SML, theory'); ax[1].plot(sm,B[:,2],'bo',mfc='none',ms=4,label='SOBI+PDML, Monte Carlo')
ax[1].set_xlabel('SNR (dB)',fontsize=8); ax[1].set_ylabel('mean of $10\\log_{10}$(MSE/CRB$_X$) (dB)',fontsize=8); ax[1].set_title('(b)',fontsize=8)
for a in ax: a.grid(True,which='both',lw=0.3); a.legend(fontsize=6); a.tick_params(labelsize=7)
plt.tight_layout(pad=0.3); plt.savefig('fig_loss.pdf')
print('worst-angle PDML/CRB_X at 0,10,20,30 dB:',np.round(np.interp([0,10,20,30],sg,A[:,0]),2))
print('MC vs theory (dB):',np.round(B[:,2]-B[:,0],2))
