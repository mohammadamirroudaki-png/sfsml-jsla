"""Reproduces the supplementary tables on a larger array, three sources and array errors
(supplementary Tables S9 and S10).  Usage:  python3 run_extra.py [outdir]
Needs doalib.py, mclib.py and chainlib.py in the same folder.  About 2-3 minutes on one core."""
import sys, time
from pathlib import Path
import numpy as np
from scipy.stats import chi2
sys.path.insert(0, str(Path(__file__).resolve().parent))
import doalib as dl
import mclib as mc
import chainlib as cl

out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / 'results_extra'
out.mkdir(parents=True, exist_ok=True); d2r = dl.d2r
log = open(out/'log.txt', 'w')
def say(s): print(s); log.write(s+'\n'); log.flush()

def summ(r, key):
    """failure: 2T(l - l_SML) < -20; MSE (dB, mean over angles) of the other runs; '= SML': every angle within 0.05 std."""
    e = r[key]; sd = r['sd_s']; bad = r[key+'_dl'] < -10; ok = ~bad
    mse = np.mean(10*np.log10(np.mean(e[ok]**2, 0)/sd**2)) if ok.sum() >= 3 else np.nan
    same = np.mean(np.max(np.abs(e-r['sml'])/sd, 1) < 0.05)
    return 100*bad.mean(), mse, 100*same

def mse_sml(r): return np.mean(10*np.log10(np.mean(r['sml']**2, 0)/r['sd_s']**2))

g3 = dl.normalize([(np.array([-9.5, -6.5, 10.])*d2r, np.array([1, 0.8*np.exp(0.7j), 0.5*np.exp(-1.1j)])),
                   (np.array([-1.5, 1.5, -20.])*d2r, np.array([1, 0.75*np.exp(-0.9j), 0.55*np.exp(1.6j)])),
                   (np.array([6.5, 9.5, 25.])*d2r, np.array([1, 0.85*np.exp(2.0j), 0.45*np.exp(-0.4j)]))], 16)
rho3 = (0.8, 0.2, -0.4)


def run_chain(groups, rhos, snr, T, nrun, seed, N=16):
    """Algorithm 1 (one SML step) and the chain's steps (ii)-(iii) on the same data."""
    Ms = [g[0].size for g in groups]; m = dl.Model(N, Ms); ths = [g[0] for g in groups]; als = [g[1] for g in groups]
    s2 = 10**(-snr/10); eta0 = m.pack(ths, als, s2); Y = m.V(eta0)
    S, _ = dl.theory_struct(m, eta0, rhos); sd = np.sqrt(dl.sorted_diag(m, S, ths)/T)
    rng = np.random.default_rng(seed); o = {k: [] for k in ('alg1', 'alg1_dl', 'chain', 'chain_dl', 'sml', 't_chain')}
    for r in range(nrun):
        X = dl.gen_data(rng, Y, rhos, s2, T); Rh = X@X.conj().T/T
        hs, _, _ = dl.scoring(m, eta0, Rh, maxit=50); Ls = m.loglik(hs, Rh); o['sml'].append(dl.group_err(m, hs, ths))
        Yh, s2h, R0 = dl.amuse(X, m.K); e = dl.alg1_start(m, Yh, s2h, 3); e1, _, _ = dl.scoring(m, e, R0, maxit=1)
        o['alg1'].append(dl.group_err(m, e1, ths)); o['alg1_dl'].append(T*(m.loglik(e1, Rh)-Ls))
        t0 = time.perf_counter(); eh, _ = cl.chain(m, X, T); o['t_chain'].append(time.perf_counter()-t0)
        o['chain'].append(dl.group_err(m, eh, ths)); o['chain_dl'].append(T*(m.loglik(eh, Rh)-Ls))
    res = {k: np.array(v) for k, v in o.items()}; res['sd_s'] = sd; return res


def run_cal_level(c, snr, T, nrun, seed, N=16):
    """Element gains (1 + 0.05c w_n) exp(j 3c deg v_n), w, v ~ N(0,1) drawn in each run; estimators assume the nominal array."""
    groups = dl.nominal(N); rhos = (0.7, -0.3)
    Ms = [g[0].size for g in groups]; m = dl.Model(N, Ms); ths = [g[0] for g in groups]; als = [g[1] for g in groups]
    s2 = 10**(-snr/10); eta0 = m.pack(ths, als, s2); Y = m.V(eta0)
    S, _ = dl.theory_struct(m, eta0, rhos); sd = np.sqrt(dl.sorted_diag(m, S, ths)/T)
    q = chi2.ppf(1-1e-3, N*N-m.p)
    rng = np.random.default_rng(seed); o = {k: [] for k in ('sml', 'chain', 'chainit', 'chain_dl', 'chainit_dl', 'gof_chain', 'gof_sml')}
    for r in range(nrun):
        g = (1+0.05*c*rng.standard_normal(N))*np.exp(1j*3.0*c*d2r*rng.standard_normal(N))
        X = dl.gen_data(rng, g[:, None]*Y, rhos, s2, T); Rh = X@X.conj().T/T
        lsat = -np.real(np.linalg.slogdet(Rh)[1])-N
        hs, _, _ = dl.scoring(m, eta0, Rh, maxit=50); Ls = m.loglik(hs, Rh)
        eh, _ = cl.chain(m, X, T); ei, _, _ = dl.scoring(m, eh, Rh, maxit=50)
        o['sml'].append(dl.group_err(m, hs, ths)); o['chain'].append(dl.group_err(m, eh, ths)); o['chainit'].append(dl.group_err(m, ei, ths))
        Lc = m.loglik(eh, Rh); Li = m.loglik(ei, Rh)
        o['chain_dl'].append(T*(Lc-Ls)); o['chainit_dl'].append(T*(Li-Ls))
        o['gof_chain'].append(2*T*(lsat-Lc)); o['gof_sml'].append(2*T*(lsat-Ls))
    res = {k: np.array(v) for k, v in o.items()}; res['sd_s'] = sd; res['q'] = q; return res


t0 = time.time(); R = {}
for i, snr in enumerate((10, 20, 30)):
    R['N32_%d' % snr] = mc.run_mc(dl.nominal(32), (0.7, -0.3), snr, 1000, 200, 6100+i, methods=('alg1', 'sml'), N=32)
    R['K3_%d' % snr] = run_chain(g3, rho3, snr, 1000, 200, 7000+i)
levels = (0.0, 0.1, 0.2, 0.4, 1.0)
for i, c in enumerate(levels):
    R['CAL_%.1f' % c] = run_cal_level(c, 20, 1000, 200, 7300+i)
np.savez(out/'mc_extra.npz', **{k+'__'+kk: v for k, res in R.items() for kk, v in res.items() if isinstance(v, np.ndarray)})
say('runs took %.0f s' % (time.time()-t0))
for snr in (10, 20, 30):
    r = R['N32_%d' % snr]; f, m_, s = summ(r, 'alg1')
    say('N=32 %2d dB: Alg1 fail %.1f%% MSE %+.2f = SML %.1f%% | SML(true) %+.2f' % (snr, f, m_, s, mse_sml(r)))
for snr in (10, 20, 30):
    r = R['K3_%d' % snr]; f1, m1, s1 = summ(r, 'alg1'); fc, mc_, sc = summ(r, 'chain')
    say('K=3 %2d dB: Alg1 fail %.1f%% MSE %+.2f = SML %.1f%% | chain fail %.1f%% MSE %+.2f = SML %.1f%% | SML(true) %+.2f | chain median %.0f ms'
        % (snr, f1, m1, s1, fc, mc_, sc, mse_sml(r), 1e3*np.median(r['t_chain'])))
rm = lambda e: np.sqrt(np.mean(e**2))/d2r
for c in levels:
    r = R['CAL_%.1f' % c]; same = np.max(np.abs(r['chainit']-r['sml']), 1) < 1e-3*d2r
    hi = np.mean(r['chainit_dl'][~same] > 1e-6) if (~same).any() else np.nan
    say('gain %.1f%%, phase %.2f deg: RMSE deg theory %.3f | SML(true) %.3f | chain %.3f | iterated %.3f | iterated = SML(true) %.0f%% (others: higher lik. %.0f%%) | chain 2T*dl<-20 %.1f%% | fit test %.1f%%'
        % (5*c, 3*c, np.sqrt(np.mean(r['sd_s']**2))/d2r, rm(r['sml']), rm(r['chain']), rm(r['chainit']), 100*same.mean(), 100*hi,
           100*np.mean(r['chain_dl'] < -10), 100*np.mean(r['gof_chain'] > r['q'])))
