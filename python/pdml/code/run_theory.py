import numpy as np, sys, time
from numpy.linalg import inv
from core import Scen
db = lambda x: 10*np.log10(x)
def analyse(sc, verbose=True, check=False):
    J = sc.J_rot(); Ji = inv(J); crb = np.diag(Ji)[sc.ith]
    if check:
        JA = sc.whittle(); relA = np.max(np.abs(np.diag(inv(JA))[sc.ith]/crb-1))
    C = sc.C_pdml(); cp = np.concatenate([np.diag(c) for c in C])
    Us, Un = sc.subspaces(); Ab = sc.Abar(Un); Ai = inv(Ab); Gi = inv(sc.Y.conj().T@sc.Y)
    gam = np.concatenate([[1+sc.sig2*Gi[k, k].real]*len(sc.th[k]) for k in range(sc.K)])
    ident = np.max(np.abs(cp/(gam*sc.sig2*np.diag(Ai)[sc.ith])-1))
    kap, Ab2, Bu, Bs = sc.kappa()
    cert = gam*np.diag(Ai)[sc.ith]/np.diag(inv(Ab+sc.sig2*Bs))[sc.ith]          # closed form (Xi_inf -> I)
    D = sc.Delta(Un); Xi = sc.Xi_inf()
    JSN = np.array([[2/sc.sig2*np.real(np.trace(Xi@q.conj().T@p)) for q in D] for p in D])
    cert2 = cp/np.diag(inv(JSN+Bs))[sc.ith]                                        # tighter (exact Xi_inf)
    csml = np.diag(sc.C_sml())
    r = dict(pd=db(cp/crb), fo=db(1+sc.sig2*kap), ce=db(cert), ce2=db(cert2), sm=db(csml/crb), ps=db(cp/csml), ident=ident)
    if check: r['relA'] = relA; r['B0err'] = np.max(np.abs(sc.B0_closed()-Bu))/np.max(np.abs(Bu))
    return r
if __name__ == '__main__':
    t0 = time.time()
    sc = Scen(snr=10); r = analyse(sc, check=True)
    print(f"[check] CRB_X: N-dim Whittle vs rotated decomposition, max rel diff = {r['relA']:.2e}")
    print(f"[check] identity C_PDML = Gamma_kk*sig2*Abar^-1 : max rel err = {r['ident']:.2e}")
    print(f"[check] closed-form B0 (phi_ab) vs numeric noise-free Whittle: rel err = {r['B0err']:.2e}")
    print("SNR | PDML/CRB_X (max,mean) | 1st-order sig2*kappa (max,mean) | cert1 max | cert2 max | SML/CRB_X (max,mean) | PDML/SML (max,mean)   [dB]")
    for snr in [-5, 0, 5, 10, 15, 20, 25, 30, 40]:
        r = analyse(Scen(snr=snr))
        f = lambda v: f"{v.max():7.3f} {v.mean():7.3f}"
        print(f"{snr:4d} | {f(r['pd'])} | {f(r['fo'])} | {r['ce'].max():7.3f} | {r['ce2'].max():7.3f} | {f(r['sm'])} | {f(r['ps'])}")
    print(f"time {time.time()-t0:.1f}s")
