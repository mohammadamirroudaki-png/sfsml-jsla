import numpy as np, json
from numpy.linalg import inv, qr
from scipy.linalg import eigh
from scipy.optimize import minimize
from core import Scen, gen, sobi, match, dml, a, ad, N
from run_mc import run
# (a) threshold at 0 dB: does the gap close with T?

# (b) Proposition 1: rank-one structured SML on z z^H (+cI) == DML ||P_A^perp z||^2 (brute-force ML, no shortcut)
rng = np.random.default_rng(3); z = rng.standard_normal(N)+1j*rng.standard_normal(N); s = np.vdot(z, z).real
def sml_brute(A, c, sig2_known=None):
    Rh = np.outer(z, z.conj())+c*np.eye(N); M = A.shape[1]; best = np.inf
    def L(x):
        beta = x[:M]+1j*x[M:2*M]; s2 = np.exp(x[2*M]) if sig2_known is None else sig2_known
        R = np.outer(A@beta, (A@beta).conj())+s2*np.eye(N); sgn, ld = np.linalg.slogdet(R)
        return ld+np.real(np.trace(np.linalg.solve(R, Rh)))
    for _ in range(6):
        x0 = rng.standard_normal(2*M+(sig2_known is None))
        r = minimize(L, x0, method='BFGS', options=dict(gtol=1e-10, maxiter=4000)); best = min(best, r.fun)
    return best
def h_th(aa, c, sig2_known=None):          # closed form of Prop. 1
    if sig2_known is None:
        return (np.log(aa+c)+(N-1)*np.log((s-aa)/(N-1)+c)+N) if aa >= s/N else N*np.log((s+c*N)/N)+N
    q = sig2_known
    return (np.log(aa+c)+1+(N-1)*np.log(q)+(s-aa+c*(N-1))/q) if aa+c >= q else N*np.log(q)+(s+c*N)/q
err = []
for trial in range(8):
    th = np.sort(rng.uniform(-0.6, 0.6, 2)); A = np.stack([a(t) for t in th], 1)
    aa = np.real(z.conj()@A@np.linalg.solve(A.conj().T@A, A.conj().T@z))
    for c, sk in [(0.0, None), (0.3, None), (0.0, 1.0), (0.2, 0.7)]:
        err.append(abs(sml_brute(A, c, sk)-h_th(aa, c, sk)))
    lam = eigh(A.conj().T@(np.outer(z, z.conj())+0.3*np.eye(N))@A, A.conj().T@A)[0].max()
    err.append(abs(lam-(0.3+aa)))
print(f"[Prop.1] max |brute-force SML - closed form h(||P_A z||^2)| and GEVP identity: {max(err):.2e}")
