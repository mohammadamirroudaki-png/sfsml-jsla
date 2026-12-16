import numpy as np, pickle, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size': 9, 'axes.grid': True, 'grid.alpha': .3, 'legend.fontsize': 7.5})
S = pickle.load(open('sweep_snr.pkl', 'rb')); S = [r for r in S if r['snr'] <= 35]
W2 = pickle.load(open('sweep2.pkl', 'rb')); W3 = pickle.load(open('sweep3.pkl', 'rb'))
MC = pickle.load(open('mc.pkl', 'rb')); D2 = pickle.load(open('thm2_decay.pkl', 'rb'))
mx = lambda a, b: (a/b-1).max()
# ---------------- Fig 1: SNR rates ----------------
snr = np.array([r['snr'] for r in S])
fig, ax = plt.subplots(figsize=(4.8, 3.4))
ax.semilogy(snr, [mx(r['cr1'], r['cX']) for r in S], 'o-', label=r'SOBI input $J_r(1)$ vs $J_X$')
ax.semilogy(snr, [mx(r['co1'], r['cX']) for r in S], 's-', label=r'AMUSE output ($L=1$) vs $J_X$')
ax.semilogy(snr, [r['epsSN'] for r in S], 'k--', lw=1, label=r'$\varepsilon_{SN}$ (Thm. 5, exact SN part)')
ax.semilogy(snr, [mx(r['co3'], r['cX']) for r in S], '^-', label=r'SOBI $L=3$, unweighted JD')
ax.semilogy(snr, [mx(r['csep1'], r['cX']) for r in S], 'v-', label=r'per-group (separate) search, $L=1$')
x0 = np.array([15, 35])
for p, y0, lab in ((1, 2e-1, r'$\propto$SNR$^{-1}$'), (2, 3e-4, r'$\propto$SNR$^{-2}$'), (3, 3e-6, r'$\propto$SNR$^{-3}$')):
    ax.semilogy(x0, y0*10**(-p*(x0-15)/10), ':', color='gray', lw=1); ax.text(x0[1]+.5, y0*10**(-p*2), lab, fontsize=7, color='gray')
ax.set_xlabel('per-element SNR (dB)'); ax.set_ylabel('relative CRB increase (max over 8 angles)')
ax.set_xlim(-6, 41); ax.legend(loc='lower left'); fig.tight_layout(); fig.savefig('../figures/fig1_snr_rates.png', dpi=170); fig.savefig('../figures/fig1_snr_rates.pdf')
# ---------------- Fig 2: geometry / spectra ----------------
fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.2))
ax = axs[0]
for snr_, mk in ((10, 'o'), (0, 's')):
    rr = [r for r in W3 if r['snr'] == snr_]
    xe = np.array([1/r['lmin'] for r in rr])
    o = np.argsort(xe)
    ax.loglog(xe[o], np.array([r['amuse'] for r in rr])[o], mk+'-', label=f'AMUSE vs $J_X$, SNR={snr_} dB')
    ax.loglog(xe[o], np.array([r['eps'] for r in rr])[o], mk+'--', mfc='none', label=rf'$\varepsilon_{{SN}}$, SNR={snr_} dB')
xx = np.logspace(-2.2, 1, 50); ax.loglog(xx, 1.92*xx**2, 'k:', lw=1, label=r'$\max_k(c_k-1)(\sigma^2/\lambda_{\min}(G))^2$')
ax.set_ylim(1e-5, 20)
ax.set_xlabel(r'$\sigma^2/\lambda_{\min}(Y^HY)$  (inverse post-separation SNR)'); ax.set_ylabel('relative CRB increase'); ax.legend(fontsize=6.5)
ax.set_title('(a) role of signature correlation', fontsize=9)
ax = axs[1]
rr = W2['Delta']; Dl = [r['Delta'] for r in rr]
ax.semilogy(Dl, [r['amuse'] for r in rr], 's-', label='AMUSE (joint)'); ax.semilogy(Dl, [r['sobi3'] for r in rr], '^-', label='SOBI L=3 (joint)')
ax.semilogy(Dl, [r['sep'] for r in rr], 'v-', label='separate per-group'); ax.set_xscale('log')
ax.set_xticks([2, 3, 4, 6, 8, 12, 20, 40]); ax.set_xticklabels(['2', '3', '4', '6', '8', '12', '20', '40']); ax.minorticks_off()
ax.set_xlabel(r'group separation $\Delta$ (deg)'); ax.set_title('(b) SNR=10 dB', fontsize=9); ax.legend()
ax = axs[2]
rr = W2['rho2']; r2 = [r['rho2'] for r in rr]
ax.semilogy(r2, [r['amuse'] for r in rr], 's-', label='AMUSE (joint)'); ax.semilogy(r2, [r['sobi3'] for r in rr], '^-', label='SOBI L=3 (joint)')
ax.semilogy(r2, [r['sep'] for r in rr], 'v-', label='separate per-group')
ax.set_xlabel(r'$\rho_2$  ($\rho_1=0.7$)'); ax.set_title(r'(c) spectral similarity, $\Delta=6^\circ$, 10 dB', fontsize=9); ax.legend()
fig.tight_layout(); fig.savefig('../figures/fig2_geometry_spectra.png', dpi=170); fig.savefig('../figures/fig2_geometry_spectra.pdf')
# ---------------- Fig 3: lags ----------------
fig, axs = plt.subplots(1, 2, figsize=(7.6, 3.1))
ax = axs[0]
for snr_, c in ((0, 'C0'), (10, 'C1'), (20, 'C2')):
    rr = [r for r in W2['L'] if r['snr'] == snr_]
    Ls = [r['L'] for r in rr]
    ax.semilogy(Ls, [r['sobi'] for r in rr], 'o-', color=c, label=f'SOBI, unweighted JD, {snr_} dB')
    ax.semilogy(Ls, [r['opt'] for r in rr], 's--', mfc='none', color=c, label=f'optimal in-subspace stage, {snr_} dB')
ax.set_xlabel('number of lags L'); ax.set_ylabel('relative CRB increase vs $J_X$'); ax.legend(fontsize=6.5); ax.set_xticks([1, 2, 3, 4, 5])
ax.set_title(r'(a) $\Delta=6^\circ$, $N=16$', fontsize=9)
ax = axs[1]
for snr_, mk in ((0, 'o'), (10, 's')):
    v = np.array(D2[snr_]); Ls = np.arange(len(v)); ok = v > 1e-12
    ax.semilogy(Ls[ok], v[ok], mk+'-', label=f'{snr_} dB')
ax.set_xlabel('L'); ax.set_ylabel(r'tr$(J_X^{-1}(J_X-J_r(L)))$'); ax.set_title('(b) lag-truncation loss (Thm. 2), N=6', fontsize=9); ax.legend()
fig.tight_layout(); fig.savefig('../figures/fig3_lags.png', dpi=170); fig.savefig('../figures/fig3_lags.pdf')
# ---------------- Fig 4: Monte Carlo ----------------
names = ['joint_wls', 'group_wls', 'group_pnls', 'group_nls']
lab = {'joint_wls': 'joint WLS on SOBI output', 'group_wls': r'per-group WLS ($C_{kk}^{-1}$)', 'group_pnls': 'per-group NLS, projected', 'group_nls': 'per-group NLS, naive'}
cfgs = [f"{r['cfg']['snr']} dB\nT={r['cfg']['T']}" for r in MC]
fig, ax = plt.subplots(figsize=(7.8, 3.3))
w = .2
for i, k in enumerate(names):
    mcv = [np.mean(10*np.log10(r['mse'][k]/r['cX'])) for r in MC]
    th = [np.mean(10*np.log10(r['sand'][k]/r['cX'])) for r in MC]
    xs = np.arange(len(MC))+(i-1.5)*w
    ax.bar(xs, mcv, w, label=lab[k]+' (MC)'); ax.plot(xs, th, 'k_', ms=9, mew=2)
ax.plot([], [], 'k_', ms=9, mew=2, label='asymptotic theory (sandwich / CRB)')
ax.set_yscale('symlog', linthresh=1); ax.set_xticks(range(len(MC))); ax.set_xticklabels(cfgs)
ax.set_ylabel(r'mean over angles of $10\log_{10}$(MSE/CRB$_X$) [dB]'); ax.legend(fontsize=6.5, ncol=2); ax.axhline(0, color='k', lw=.6)
fig.tight_layout(); fig.savefig('../figures/fig4_montecarlo.png', dpi=170); fig.savefig('../figures/fig4_montecarlo.pdf')
print('figures written')
