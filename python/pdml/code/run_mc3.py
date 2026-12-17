import numpy as np, json
from numpy.linalg import inv, eigh
from core import Scen
from run_mc import run
dop = (0.7*np.exp(0.6j), 0.6*np.exp(-0.9j))
def plainwhite_factor(snr):           # predicted inflation for inconsistent (plain-whitened) separation
    sc = Scen(snr=snr); R0 = sc.Y@sc.Y.conj().T+sc.sig2*np.eye(16); w, U = eigh(R0); o = np.argsort(w)[::-1]
    Us, ls = U[:, o[:2]], w[o[:2]]; Wp = (Us/np.sqrt(ls)).conj().T; B = Wp@sc.Y
    e, V = eigh(B@np.diag(sc.rho.real)@B.conj().T); V = V[:, np.argsort(e)[::-1]]
    Mb = np.linalg.pinv(sc.Y)@(Us*np.sqrt(ls))@V; Gam = np.eye(2)+sc.sig2*inv(sc.Y.conj().T@sc.Y)
    return [np.real(Mb[:, k].conj()@Gam@Mb[:, k])/abs(Mb[k, k])**2/Gam[k, k].real for k in range(2)]
out = []
for snr in [10, 20]:
    out.append(run(snr=snr, ntr=600, variant='sobi3', seed=11, tag='SOBI-L3'))
    out.append(run(snr=snr, ntr=600, rho=(0.7, 0.68), seed=12, tag='rho2=.68'))
    out.append(run(snr=snr, ntr=600, rho=dop, variant='amuse', seed=13, tag='Dop-herm'))
    out.append(run(snr=snr, ntr=600, rho=dop, variant='both', seed=14, tag='Dop-H+aH'))
    r = run(snr=snr, ntr=600, variant='plainwhite', seed=15, tag='plain-wht'); f = plainwhite_factor(snr)
    print(f"   predicted inflation for plain whitening (per group): {np.round(f,3)}  -> mean {10*np.log10(np.mean(f)):.2f} dB"); out.append(r)
json.dump(out, open('../logs/mc_variants.json', 'w'), default=float, indent=1)
