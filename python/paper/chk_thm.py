"""Numerical checks of Lemma sml-bounds (i),(iii) in the theorem's parameterisation eta=(theta, Re/Im alpha_{k,2:}, P, s2),
y_k = sqrt(P_k) A(theta_k)[1, alpha_k2..]."""
import numpy as np
from lb_core import scenario, steer, dsteer
N=16; g=scenario(N); K=2; Ms=[4,4]
th0=[x[0] for x in g]; al0=[x[1]/x[1][0] for x in g]; P0=[abs(x[1][0])**2 for x in g]   # alpha_k1=1, P_k=|alpha_k1|^2 (unit-power sources)
def pack(ths,als,P,s2):
    u=[]
    for t in ths: u+=list(t)
    for a in als: u+=list(np.ravel(np.column_stack([a[1:].real,a[1:].imag])))
    return np.array(u+list(P)+[s2])
nu=sum(Ms)+sum(2*(m-1) for m in Ms); p=nu+K+1
def Y(e):
    o=0; ths=[]
    for m in Ms: ths.append(e[o:o+m]); o+=m
    out=[]
    for k,m in enumerate(Ms):
        r=e[o:o+2*(m-1)]; o+=2*(m-1); a=np.r_[1,r[0::2]+1j*r[1::2]]
        out.append(np.sqrt(e[nu+k])*steer(N,ths[k])@a)
    return np.column_stack(out)
def R(e): Yv=Y(e); return Yv@Yv.conj().T+e[-1]*np.eye(N)
def dR(e,h=1e-7):
    return [(R(e+h*np.eye(p)[i])-R(e-h*np.eye(p)[i]))/(2*h) for i in range(p)]
def scales(s2): s=np.sqrt(s2); return np.r_[s*np.ones(nu),np.ones(K),s2]
def F(e):
    Ri=np.linalg.inv(R(e)); X=[Ri@d for d in dR(e)]
    return np.array([[np.real(np.sum(a.T*b)) for b in X] for a in X])
def Abar(e):
    Yv=Y(e); Pi=np.eye(N)-Yv@np.linalg.pinv(Yv); A=np.zeros((nu,nu)); h=1e-7
    a=[(Y(e+h*np.eye(p)[i])-Y(e-h*np.eye(p)[i]))/(2*h) for i in range(nu)]
    for i in range(nu):
        for j in range(nu):
            A[i,j]=2*np.real(np.sum(np.conj(a[j])*(Pi@a[i])))      # = 2 sum_k Re(a_q^H Pi a_p) (same-group only nonzero)
    return A
print('(i)  ||D F D - blkdiag(Abar, diag(1/P^2), N-K)|| / ||F0||  vs SNR:')
for snr in (0,10,20,30,40):
    s2=10**(-snr/10); e=pack(th0,al0,P0,s2); D=np.diag(scales(s2))
    F0=np.zeros((p,p)); F0[:nu,:nu]=Abar(e); F0[nu:nu+K,nu:nu+K]=np.diag(1/np.array(P0)**2); F0[-1,-1]=N-K
    DFD=D@F(e)@D; print('   SNR %2d dB: rel. dev %.2e | lambda_min(DFD) %.3f'%(snr,np.linalg.norm(DFD-F0)/np.linalg.norm(F0),np.linalg.eigvalsh(DFD).min()))
print('(iii) ||D(Hess + F)D|| / ||Delta||_eta  for random Delta with block sizes (s2, s, 1):')
rng=np.random.default_rng(1)
def ll(e,Rh): Rm=R(e); return -np.linalg.slogdet(Rm)[1]-np.real(np.trace(np.linalg.solve(Rm,Rh)))
for snr in (10,20,30,40):
    s2=10**(-snr/10); s=np.sqrt(s2); e=pack(th0,al0,P0,s2); D=np.diag(scales(s2)); Yv=Y(e)
    Pi=np.eye(N)-Yv@np.linalg.pinv(Yv); PY=np.eye(N)-Pi
    Z=(rng.standard_normal((N,N))+1j*rng.standard_normal((N,N)))/2; Z=Z+Z.conj().T
    Dl=s2*Pi@Z@Pi+s*(Pi@Z@PY+PY@Z@Pi)+PY@Z@PY; Dl*=1e-3
    nrm=max(np.linalg.norm(Pi@Dl@Pi,2)/s2,np.linalg.norm(Pi@Dl@PY,2)/s,np.linalg.norm(PY@Dl@PY,2))
    Rh=R(e)+Dl; hstep=D.diagonal()*1e-4
    H=np.zeros((p,p))
    for i in range(p):
        for j in range(i,p):
            ei=np.eye(p)[i]*hstep[i]; ej=np.eye(p)[j]*hstep[j]
            H[i,j]=H[j,i]=(ll(e+ei+ej,Rh)-ll(e+ei-ej,Rh)-ll(e-ei+ej,Rh)+ll(e-ei-ej,Rh))/(4*hstep[i]*hstep[j])
    print('   SNR %2d dB: ratio %.2f'%(snr,np.linalg.norm(D@(H+F(e))@D,2)/nrm))
