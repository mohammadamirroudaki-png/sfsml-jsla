import numpy as np, pickle, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from lb_core import scenario, steer, random_geometry, pdml_C, d2r
from w07_core import Model
from w07_theory import sandwich_theta, crb_X
N=16; K=2; m=Model(N,[4,4]); rhos=(0.7,-0.3); T=1000; g=scenario(N)
ths=[x[0] for x in g]; als=[x[1] for x in g]
def srt_diag(v): return np.concatenate([v[m.ith[k]][np.argsort(ths[k])] for k in range(K)])
snrs=[-5,0,5,10,15,20,25,30]; th={'CRB_X':[],'SML':[],'PDML':[]}; mc={'prop':[],'sml':[],'mp':[],'fbss':[]}; ordok=[]; fails=[]
for s in snrs:
    s2=10**(-s/10); eta0=m.pack(ths,als,s2); Y=m.V(eta0)
    th['SML'].append(np.mean(srt_diag(np.diag(sandwich_theta(m,eta0,rhos)[0])))/T/d2r**2)
    th['CRB_X'].append(np.mean(srt_diag(np.diag(crb_X(m,eta0,rhos))))/T/d2r**2)
    pd=np.concatenate([np.diag(pdml_C(N,ths[k],als[k],np.delete(Y,k,axis=1),s2)[0])[np.argsort(ths[k])] for k in range(K)])
    th['PDML'].append(np.mean(pd)/T/d2r**2)
    R=pickle.load(open('fig_nom_%g.pkl'%s,'rb')); ok=[r for r in R if r['Mh']==[4,4]]; ordok.append(len(ok)/len(R))
    fails.append(np.mean([r['dl']<-10 for r in ok]))
    for k in mc:
        e=np.array([r[k] for r in (ok if k=='prop' else R)]); mc[k].append(np.mean(e**2)/d2r**2)
plt.figure(figsize=(3.45,2.6))
plt.semilogy(snrs,th['CRB_X'],'k-',lw=1,label='CRB$_X$'); plt.semilogy(snrs,th['SML'],'k--',lw=1,label='SML (theory)')
plt.semilogy(snrs,th['PDML'],'k:',lw=1,label='PDML (theory)')
plt.semilogy(snrs,mc['prop'],'bo',ms=4,mfc='none',label='proposed'); plt.semilogy(snrs,mc['sml'],'g+',ms=5,label='SML (true start)')
plt.semilogy(snrs,mc['mp'],'rs',ms=3.5,mfc='none',label='SOBI+pencil'); plt.semilogy(snrs,mc['fbss'],'m^',ms=3.5,mfc='none',label='FB-SS ESPRIT')
plt.xlabel('SNR (dB)',fontsize=8); plt.ylabel('MSE (deg$^2$), mean over paths',fontsize=8); plt.xticks(fontsize=7); plt.yticks(fontsize=7)
plt.grid(True,which='both',lw=0.3); plt.legend(fontsize=6,ncol=2,loc='lower left'); plt.tight_layout(pad=0.3); plt.savefig('fig_mse_snr.pdf')
print('nominal: SNR',snrs); print(' order correct %',np.round(100*np.array(ordok),1)); print(' failures among correct-order %',np.round(100*np.array(fails),1))
print(' proposed/SML-theory dB',np.round(10*np.log10(np.array(mc['prop'])/np.array(th['SML'])),2))
print(' SML(true)/SML-theory dB',np.round(10*np.log10(np.array(mc['sml'])/np.array(th['SML'])),2))
print(' SML-theory/CRB_X dB',np.round(10*np.log10(np.array(th['SML'])/np.array(th['CRB_X'])),2))
print(' pencil/SML-theory dB',np.round(10*np.log10(np.array(mc['mp'])/np.array(th['SML'])),1),' FBSS/SML-theory dB',np.round(10*np.log10(np.array(mc['fbss'])/np.array(th['SML'])),1))
# random geometries with estimated orders
for s in (0,10,20,30):
    R=pickle.load(open('fig_rand_%g.pkl'%s,'rb')); s2=10**(-s/10); sd={}
    for gi in range(60):
        grp=random_geometry(np.random.default_rng(1000+gi),far_lo=10,far_hi=20)
        t_=[x[0] for x in grp]; a_=[x[1]*np.sqrt(N)/np.linalg.norm(steer(N,x[0])@x[1]) for x in grp]
        e0=m.pack(t_,a_,s2); v=np.diag(sandwich_theta(m,e0,rhos)[0])/T
        sd[gi]=np.sqrt(np.concatenate([v[m.ith[k]][np.argsort(t_[k])] for k in range(K)]))
    ok=[r for r in R if r['Mh']==[4,4]]; f=np.array([r['dl']<-10 for r in ok]); b=np.array([r['dl']>10 for r in ok])
    good=[r for r,fl in zip(ok,f) if not fl]
    def med(key,rr):
        v=[]
        for gi in range(60):
            e=[(r[key]/sd[gi])**2 for r in rr if r['gi']==gi]
            if e: v.append(10*np.log10(np.mean(e)))
        return np.median(v)
    outl=lambda key: np.mean([np.max(np.abs(r[key])/sd[r['gi']])>10 for r in R])
    print('rand %2d dB: order correct (both groups) %.1f%% | among them: failure %.1f%%, better than truth-SML %.1f%% | median-over-geometries norm. MSE: proposed %.2f, SML(true) %.2f, pencil %.2f dB | outliers: pencil %.0f%%, FBSS %.0f%%'%(
        s,100*len(ok)/len(R),100*f.mean(),100*b.mean(),med('prop',good),med('sml',R),med('mp',R),100*outl('mp'),100*outl('fbss')))
