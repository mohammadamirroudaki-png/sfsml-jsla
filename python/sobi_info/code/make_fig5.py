import numpy as np, pickle, matplotlib, os
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size': 9, 'axes.grid': True, 'grid.alpha': .3, 'legend.fontsize': 7.5})
out = os.environ.get('FIGDIR', '../figures')
B = pickle.load(open('thm6_bound_check.pkl', 'rb'))
CV = pickle.load(open('complex_variants.pkl', 'rb'))
K3 = pickle.load(open('k3.pkl', 'rb'))
fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.2))
ax = axs[0]
cats = {'SNR=': ('SNR sweep', 'o'), 'rho2': ('spectral similarity', 's'), 'D=': ('spatial correlation', '^'), 'rand': ('random geometries', 'D')}
for key, (lab, mk) in cats.items():
    rr = [r for r in B if (r['tag'].startswith(key) if key != 'D=' else (' D=' in r['tag'] and not r['tag'].startswith('rand')))]
    if key == 'SNR=': rr = [r for r in rr if ' D=' not in r['tag']]
    ax.loglog([r['actual'] for r in rr], [r['eps_SN']+r['eta_S'] for r in rr], mk, mfc='none', label=lab)
lim = [1e-9, 50]; ax.loglog(lim, lim, 'k-', lw=.8, label='bound = exact')
ax.set_xlim(lim); ax.set_ylim(lim)
ax.set_xlabel('exact relative CRB increase (AMUSE vs $J_X$)'); ax.set_ylabel(r'certificate $\varepsilon_{SN}+\eta_{\mathcal{S}}$')
ax.set_title('(a) Theorem 6 in 36 configurations', fontsize=9); ax.legend(fontsize=6.5)
ax = axs[1]
snr = [r['snr'] for r in CV]
ax.semilogy(snr, [r['herm'] for r in CV], 'o-', label='AMUSE, Hermitian part only')
ax.semilogy(snr, [r['full'] for r in CV], 's-', label='JD of Hermitian + anti-Hermitian parts')
ax.semilogy(snr, [r['r1'] for r in CV], '^-', label=r'SOBI input $J_r(1)$')
ax.semilogy(snr, [r['eps'] for r in CV], 'k--', lw=1, label=r'$\varepsilon_{SN}$')
x0 = np.array([10, 30]); ax.semilogy(x0, 0.6*10**(-(x0-10)/10), ':', color='gray'); ax.text(26, 0.6*10**(-1.7), r'$\propto$SNR$^{-1}$', fontsize=7, color='gray')
ax.set_xlabel('per-element SNR (dB)'); ax.set_ylabel(r'relative CRB increase vs $J_X$')
ax.set_title(r'(b) Doppler: $\rho=(0.7e^{j0.6},0.6e^{-j0.9})$', fontsize=9); ax.legend(fontsize=6.5)
ax = axs[2]
snr = [r['snr'] for r in K3]
ax.semilogy(snr, [r['loss'] for r in K3], 'o-', label='AMUSE vs $J_X$ (12 angles)')
ax.semilogy(snr, [r['eps'] for r in K3], 'k--', lw=1, label=r'$\varepsilon_{SN}$')
x0 = np.array([10, 30]); ax.semilogy(x0, 3e-4*10**(-2*(x0-10)/10), ':', color='gray'); ax.text(22, 3e-4*10**(-2.6), r'$\propto$SNR$^{-2}$', fontsize=7, color='gray')
ax.set_xlabel('per-element SNR (dB)'); ax.set_title('(c) $K=3$ groups (exact identity to $4\\times10^{-11}$)', fontsize=9); ax.legend(fontsize=6.5)
fig.tight_layout(); fig.savefig(f'{out}/fig5_certificate_doppler.png', dpi=170); fig.savefig(f'{out}/fig5_certificate_doppler.pdf')
print('fig5 written')
