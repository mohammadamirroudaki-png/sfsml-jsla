import numpy as np, pickle, time, sys
from estimators import *
configs = [dict(snr=10, T=1000, trials=600), dict(snr=10, T=200, trials=500), dict(snr=10, T=5000, trials=400),
           dict(snr=0, T=1000, trials=500), dict(snr=20, T=1000, trials=500), dict(snr=30, T=1000, trials=400)]
res = []
for c in configs:
    t0 = time.time()
    m = Model(centers=(-3, 3), snr_db=c['snr'])
    s1 = sobi_info(m, 1); fit = Fitter(m, s1['Sw'])
    sw = sandwich(fit, s1['Sw'])
    JX = J_full(m)
    cX = theta_crb_diag(JX, 8); cO = theta_crb_diag(s1['Jo'], 8, drop=m.idx_rho); cS = sep_crb_diag(m, s1['GD'], s1['Sw'])
    rng = np.random.default_rng(12345+c['snr']+c['T'])
    E = {k: [] for k in sw}; Wh = []; fails = 0
    for i in range(c['trials']):
        x = gen_data(m, c['T'], rng); R0, Rs = sample_covs(x, 1)
        Yh, s2 = sobi(R0, Rs)
        Wh.append(omega_vec(Yh, s2))
        try:
            e = fit.all_estimates(Yh, s2)
        except Exception as ex:
            fails += 1; continue
        for k in E: E[k].append(e[k]-m.ang.ravel())
    E = {k: np.array(v) for k, v in E.items()}
    Wh = np.array(Wh); w0 = omega_true(m)
    emp_cov_w = c['T']*np.cov((Wh-w0).T)
    T = c['T']
    out = dict(cfg=c, cX=cX/T, cO=cO/T, cS=cS/T, sand={k: np.diag(v)/T for k, v in sw.items()},
               mse={k: (v**2).mean(0) for k, v in E.items()}, bias={k: v.mean(0) for k, v in E.items()},
               var_ratio_omega=np.median(np.diag(emp_cov_w)/np.diag(s1['Sw'])), fails=fails)
    res.append(out)
    print(f"=== SNR={c['snr']} dB, T={T}, trials={c['trials']} ({time.time()-t0:.0f}s) fails={fails}  median empirical/theory var of SOBI output = {out['var_ratio_omega']:.3f}")
    print('  RMSE/sqrt(CRB_X) per angle  [8 angles]       | mean over angles of 10log10(MSE/CRB_X)')
    for k in E:
        r = np.sqrt(out['mse'][k]/out['cX'])
        print(f'  {k:>11}: MC ', np.round(r, 3), f'| {np.mean(10*np.log10(out["mse"][k]/out["cX"])):6.2f} dB   theory(sandwich) {np.mean(10*np.log10(out["sand"][k]/out["cX"])):6.2f} dB')
    print(f'  bounds: CRB_SOBI/CRB_X mean {np.mean(10*np.log10(out["cO"]/out["cX"])):.3f} dB, CRB_sep/CRB_X mean {np.mean(10*np.log10(out["cS"]/out["cX"])):.3f} dB, max {np.max(10*np.log10(out["cS"]/out["cX"])):.3f} dB', flush=True)
pickle.dump(res, open('mc.pkl', 'wb'))
