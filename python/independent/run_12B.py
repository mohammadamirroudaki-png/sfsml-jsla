"""Reproduces Fig. 2 (fig_struct.pdf) and supplementary Tables S6-S8: theory check, structured vs
unstructured bounds and the Monte Carlo runs A-E.  Usage:  python3 run_12B.py [outdir]
Needs numpy, scipy, matplotlib; doalib.py and mclib.py in the same folder."""
import sys, time, json
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import doalib as dl
import mclib as mc

out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / 'results_12B'
out.mkdir(parents=True, exist_ok=True)
N = 16; m = dl.Model(N, [4, 4]); RHO = (0.7, -0.3)


def sn_crb(groups, s2):
    """Stoica-Nehorai unstructured stochastic CRB (x T), white Gaussian sources."""
    th = np.concatenate([g[0] for g in groups]); A = dl.steer(N, th); dA = dl.dsteer(N, th); D = th.size
    P = np.zeros((D, D), complex); o = 0
    for t, a in groups:
        P[o:o+t.size, o:o+t.size] = np.outer(a, a.conj()); o += t.size
    R = A@P@A.conj().T+s2*np.eye(N); Pp = np.eye(N)-A@np.linalg.pinv(A)
    H = dA.conj().T@Pp@dA; G = P@A.conj().T@np.linalg.solve(R, A)@P
    return s2/2*np.linalg.inv(np.real(H*G.T))


def hs_limits(groups):
    """sigma^-2 T CRB as sigma -> 0: structured (Pperp_[A_k, Y_-k]) and unstructured (Pperp_A), per group."""
    th = np.concatenate([g[0] for g in groups]); A = dl.steer(N, th)
    Y = np.column_stack([dl.steer(N, t)@a for t, a in groups]); s, u = [], []
    for k, (t, a) in enumerate(groups):
        Ak = dl.steer(N, t); dAk = dl.dsteer(N, t); Yo = np.delete(Y, k, axis=1)
        for Bm, lst in ((np.hstack([Ak, Yo]), s), (A, u)):
            Pp = np.eye(N)-Bm@np.linalg.pinv(Bm); H = dAk.conj().T@Pp@dAk
            lst.append(np.diag(0.5*np.linalg.inv(np.real(H*np.outer(a, a.conj()).T))))
    return np.concatenate(s), np.concatenate(u)


def eta0_of(groups, s2):
    return m.pack([g[0] for g in groups], [g[1] for g in groups], s2)


log = open(out/'log.txt', 'w')
def say(*a):
    s = ' '.join(str(x) for x in a); print(s); log.write(s+'\n'); log.flush()

# 1. check against the reference theory values (brief section 6 / res_chk_id)
g = dl.nominal(N)
for snr in (0, 10, 20, 30):
    s2 = 10**(-snr/10); e0 = eta0_of(g, s2)
    S, Fi = dl.theory_struct(m, e0, RHO); Cx = dl.crb_X(m, e0, RHO)
    r = 10*np.log10(np.diag(S)/np.diag(Cx))
    say('check SNR %2d: iid-SML/CRB_X worst %.2f mean %.2f (ref 2.17/0.84, 0.51/0.22, 0.06/0.03, 0.01/0.00)' % (snr, r.max(), r.mean()))

# 2. structured vs unstructured CRB (white sources), nominal and 60 random geometries
for snr in (0, 10, 20, 30):
    s2 = 10**(-snr/10); _, Fis = dl.theory_struct(m, eta0_of(g, s2), (0., 0.))
    r = 10*np.log10(np.diag(sn_crb(g, s2))/np.diag(Fis))
    say('nominal SNR %2d: unstructured/structured CRB per angle %.1f..%.1f dB, mean %.1f' % (snr, r.min(), r.max(), r.mean()))
ls_, lu_ = hs_limits(g); say('nominal high-SNR gap per angle (dB):', np.round(10*np.log10(lu_/ls_), 1))
geoms = [dl.normalize(dl.random_geometry(np.random.default_rng(1000+gi), far_lo=10, far_hi=20), N) for gi in range(60)]
for snr in (0, 10, 20, 30):
    s2 = 10**(-snr/10); v = []
    for gg in geoms:
        _, Fis = dl.theory_struct(m, eta0_of(gg, s2), (0., 0.)); v.append(np.mean(10*np.log10(np.diag(sn_crb(gg, s2))/np.diag(Fis))))
    v = np.array(v)
    say('random SNR %2d: median %.1f dB, 10%% %.1f, 90%% %.1f, min %.1f' % (snr, np.median(v), np.percentile(v, 10), np.percentile(v, 90), v.min()))

# 3. Monte Carlo A-E (400 runs per setting, the seeds used for the paper)
base1 = np.array([-40., -10., 10., 35.]); a1, a2 = g[0][1], g[1][1]
geom_delta = lambda d: dl.normalize([(base1*dl.d2r, a1), ((base1+d)*dl.d2r, a2)], N)
R = {}; t0 = time.time(); NR = 400
for i, snr in enumerate((-5, 0, 5, 10, 15, 20, 25, 30)):
    R['A_%d' % snr] = mc.run_mc(g, RHO, snr, 1000, NR, 1000+i)
for i, d in enumerate((1, 2, 3, 4, 6, 8, 12)):
    R['B_%d' % d] = mc.run_mc(geom_delta(d), RHO, 10, 1000, NR, 2000+i)
    R['C_%d' % d] = mc.run_mc(geom_delta(d), (0.0, 0.0), 10, 1000, NR, 3000+i)
for i, snr in enumerate((10, 20, 30)):
    R['D_%d' % snr] = mc.run_mc(g, RHO, snr, 1000, NR, 4000+i, kind='qpsk', methods=('alg1', 'sml'))
for i, r2 in enumerate((-0.3, 0.2, 0.4, 0.5, 0.6, 0.65, 0.7)):
    R['E_%g' % r2] = mc.run_mc(g, (0.7, r2), 20, 1000, NR, 5000+i, methods=('alg1', 'sml'))
np.savez(out/'mc_12B.npz', **{k+'__'+kk: v for k, res in R.items() for kk, v in res.items()})
say('Monte Carlo: %d settings x %d runs in %.0f s' % (len(R), NR, time.time()-t0))


def summ(res, key, rule):
    e = res[key]; sd = res['sd_s']
    bad = {'dl': lambda: res[key+'_dl'] < -10, 'z_s': lambda: np.max(np.abs(e)/sd, 1) > 10,
           'z_u': lambda: np.max(np.abs(e)/res['sd_u'], 1) > 10, 'deg': lambda: np.max(np.abs(e), 1) > dl.d2r}[rule]()
    ok = ~bad
    return 100*bad.mean(), (np.mean(10*np.log10(np.mean(e[ok]**2, 0)/sd**2)) if ok.sum() >= 3 else np.nan)

for snr in (-5, 0, 5, 10, 15, 20, 25, 30):
    r = R['A_%d' % snr]
    say('A %3d dB: Alg1 fail %.1f%% MSE %+.2f | SML(true) %+.2f | MODE >1deg %.0f%% | t_alg1 %.1f ms' % (
        snr, *summ(r, 'alg1', 'dl'), summ(r, 'sml', 'z_s')[1], summ(r, 'mode', 'deg')[0], 1e3*np.median(r['t_alg1'])))
for tag in ('B', 'C'):
    for d in (1, 2, 3, 4, 6, 8, 12):
        r = R['%s_%d' % (tag, d)]
        say('%s %2d deg: Alg1 fail %.1f%% MSE %+.2f | MODE %+.2f | MODE start fail %.1f%% MSE %+.2f | unstr. theory %+.2f' % (
            tag, d, *summ(r, 'alg1', 'dl'), summ(r, 'mode', 'z_u')[1], *summ(r, 'ms', 'dl'), np.mean(10*np.log10(r['sd_u']**2/r['sd_s']**2))))
for snr in (10, 20, 30):
    r = R['D_%d' % snr]; same = np.mean(np.max(np.abs(r['alg1']-r['sml'])/r['sd_s'], 1) < 0.05)
    say('D QPSK %2d dB: Alg1 fail %.1f%% MSE %+.2f | SML(true) %+.2f | same %.1f%%' % (snr, *summ(r, 'alg1', 'dl'), summ(r, 'sml', 'z_s')[1], 100*same))
for r2 in (-0.3, 0.2, 0.4, 0.5, 0.6, 0.65, 0.7):
    r = R['E_%g' % r2]; say('E rho2 %+.2f: Alg1 fail %.1f%% MSE %+.2f | SML(true) %+.2f' % (r2, *summ(r, 'alg1', 'dl'), summ(r, 'sml', 'z_s')[1]))

# 4. figure (plain matplotlib)
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
deltas = np.array([1, 2, 3, 4, 6, 8, 12]); col = lambda tag, key, rule: np.array([summ(R['%s_%d' % (tag, d)], key, rule) for d in deltas])
dfine = np.arange(1, 12.01, 0.25); ut = []
for d in dfine:
    gg = geom_delta(d); S, _ = dl.theory_struct(m, eta0_of(gg, 0.1), RHO)
    ut.append(np.mean(10*np.log10(mc.unstruct_sd(N, gg, 0.1, RHO)/dl.sorted_diag(m, S, [x[0] for x in gg]))))
plt.rcParams.update({'font.size': 9, 'axes.labelsize': 9, 'legend.fontsize': 7, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
                     'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42})
fig, ax = plt.subplots(figsize=(3.35, 2.15))
ax.axhline(0, color='#9a9a9a', lw=0.8, zorder=0); ax.plot(dfine, ut, 'k--', lw=1.0, label='unstructured SML theory')
ma, mw, sa, sw, pa = col('B', 'mode', 'z_u'), col('C', 'mode', 'z_u'), col('B', 'ms', 'dl'), col('C', 'ms', 'dl'), col('B', 'alg1', 'dl')
ax.plot(deltas, ma[:, 1], 's', mfc='none', mec='#9c7b5f', ms=5, label='MODE')
ax.plot(deltas, mw[:, 1], 'x', color='#9c7b5f', ms=5, label='MODE, white sources')
ax.plot(deltas[sa[:, 0] < 5], sa[sa[:, 0] < 5, 1], '^', color='#3f6e4a', ms=5, label='MODE start + one SML step')
ax.plot(deltas[sw[:, 0] < 5], sw[sw[:, 0] < 5, 1], 'v', mfc='none', mec='#3f6e4a', ms=5, label='same, white sources')
ax.plot(deltas, pa[:, 1], 'o', color='#1f5fbf', ms=4.5, zorder=5, label='proposed (Algorithm 1)')
ax.text(12.5, -1.2, 'structured SML theory', ha='right', va='top', fontsize=7, color='#6B6B6B')
ax.set_xlabel('inter-source path spacing (deg)'); ax.set_ylabel('MSE / structured\nSML theory (dB)')
ax.set_xticks(deltas); ax.set_xlim(0.4, 12.6); ax.set_ylim(-3.5, 23); ax.legend(loc='upper right', frameon=False)
fig.savefig(out/'fig_struct.pdf', bbox_inches='tight'); plt.close(fig)
say('wrote', out/'fig_struct.pdf')
