import numpy as np, sys, time
from lb_core import scenario, steer, gen_data, sobi, match, random_geometry
from order_sel import select_order
snr=float(sys.argv[1]); mode=sys.argv[2]; n=int(sys.argv[3]); T=1000; N=16; K=2; rhos=(0.7,-0.3); s2=10**(-snr/10)
cnt={'correct':0,'under':0,'over':0}; t0=time.time(); tot=0
for r in range(n):
    if mode=='nom': grp=scenario(N); rng=np.random.default_rng(31000+r+int(snr))
    else: grp=random_geometry(np.random.default_rng(1000+r%60),far_lo=10,far_hi=20); rng=np.random.default_rng(77000+r+int(snr))
    Y=np.column_stack([steer(N,g[0])@g[1]*np.sqrt(N)/np.linalg.norm(steer(N,g[0])@g[1]) for g in grp])
    X=gen_data(rng,Y,rhos,s2,T); Yh,s2h=sobi(X,K); Yh=match(Yh,Y)
    for k in range(K):
        M,_,_=select_order(Yh[:,k],np.delete(Yh,k,axis=1),s2h,T,N,K); tot+=1
        cnt['correct' if M==4 else ('under' if M<4 else 'over')]+=1
print('SNR %g %s: groups %d | correct %.1f%% under %.1f%% over %.1f%% | %.0f s'%(snr,mode,tot,100*cnt['correct']/tot,100*cnt['under']/tot,100*cnt['over']/tot,time.time()-t0))
