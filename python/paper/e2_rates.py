"""E2-B: local contraction factors (closed form) on random geometries: proposed vs baselines."""
import numpy as np, sys
from lb_core import *
rng=np.random.default_rng(21)
def sage_rate(N,th,al,Pi_out):
    # sequential single-path update with fixed-amplitude subtraction (Feder-Weinstein/SAGE type), far paths projected out
    cols=[]
    for i in (0,1):
        a=steer(N,th[i:i+1])[:,0]; da=dsteer(N,th[i:i+1])[:,0]
        cols+=[al[i]*da,a,1j*a]
    Jm=Pi_out@np.stack(cols,1); Jr=np.vstack([Jm.real,Jm.imag]); H=Jr.T@Jr
    Dl=np.zeros_like(H); Dl[:3,:3]=H[:3,:3]; Dl[3:,:3]=H[3:,:3]; Dl[3:,3:]=H[3:,3:]
    G=np.eye(6)-np.linalg.solve(Dl,H); return max(abs(np.linalg.eigvals(G)))
res={}
for N,ell in ((16,4),(32,8)):
    Ns=N-ell; R={'gs':[],'jac':[],'nosobi':[],'nosobi_div':[],'nowin':[],'sage':[]}
    for g in range(150):
        groups=random_geometry(rng); Y=np.column_stack([steer(N,th)@al for th,al in groups])
        for k,(th,al) in enumerate(groups):
            Yo=np.delete(Y,k,axis=1)
            Pi=Pi_projector(Ns,constraints(N,ell,th[2:],double=True,Yother=Yo))
            J=jacobian_cf(th[:2],al[:2],Pi,ell)
            R['jac'].append(max(abs(np.linalg.eigvals(J)))); R['gs'].append(max(abs(np.linalg.eigvals(gs_matrix(J)))))
            # no SOBI: per-snapshot data; other-source paths inside the main lobe of the cluster join the ZF
            uc=np.mean(np.sin(th[:2])); tha,ala=groups[1-k]
            inl=np.abs(np.sin(tha)-uc)<2/Ns
            th_l=np.r_[th[:2],tha[inl]]; o=np.argsort(th_l); th_l=th_l[o]
            th_n=np.r_[th[2:],tha[~inl]]
            Pn=Pi_projector(Ns,constraints(N,ell,th_n,double=True))
            rs=[]
            for t in range(40):
                s=(rng.standard_normal(2)+1j*rng.standard_normal(2))/np.sqrt(2)
                al_l=np.r_[al[:2]*s[0],ala[inl]*s[1]][o]
                Jn=jacobian_cf(th_l,al_l,Pn,ell); rs.append(max(abs(np.linalg.eigvals(gs_matrix(Jn)))))
            rs=np.array(rs); R['nosobi'].append(np.median(rs)); R['nosobi_div'].append(np.mean(rs>=1))
            # no window: the far paths join the ZF of the lobe (m=4), other groups nulled
            Pw=Pi_projector(Ns,constraints(N,ell,np.zeros(0),double=False,Yother=Yo))
            J4=jacobian_cf(th,al,Pw,ell); R['nowin'].append(max(abs(np.linalg.eigvals(gs_matrix(J4)))))
            # sequential subtraction with fixed amplitudes (SAGE-type), full array, far + other groups projected out
            Pout=Pperp(np.hstack([steer(N,th[2:]),Yo]))
            R['sage'].append(sage_rate(N,th,al,Pout))
    res[N]=R
    q=lambda x: '%.2f / %.2f / %.2f (rho>=1: %d%%)'%(*np.percentile(x,[10,50,90]),round(100*np.mean(np.array(x)>=1)))
    print('N=%d, ell=%d (%d group-instances): 10/50/90%% of rho'%(N,ell,len(R['gs'])))
    print('  proposed, GS order          :',q(R['gs']))
    print('  proposed, Jacobi order      :',q(R['jac']))
    print('  no SOBI (per snapshot)      :',q(R['nosobi']),' mean P(rho>=1 per snapshot) %.0f%%'%(100*np.mean(R['nosobi_div'])))
    print('  no window (far paths in ZF) :',q(R['nowin']))
    print('  fixed-amplitude subtraction :',q(R['sage']))
    print('  proposed faster than no-SOBI %.0f%%, than no-window %.0f%%, than subtraction %.0f%%'%(
        100*np.mean(np.array(R['gs'])<np.array(R['nosobi'])),100*np.mean(np.array(R['gs'])<np.array(R['nowin'])),100*np.mean(np.array(R['gs'])<np.array(R['sage']))))
np.save('e2_rates.npy',res,allow_pickle=True)
