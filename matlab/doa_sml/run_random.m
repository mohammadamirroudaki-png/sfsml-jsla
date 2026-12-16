% Random geometries (known path counts): failures and MSE of the full chain against the truth-started SML
if ~exist('ngeo','var'), ngeo = 60; end
if ~exist('nrun','var'), nrun = 8; end
if ~exist('snrs','var'), snrs = [0 10 20 30]; end
N = 16; T = 1000; rhos = [0.7 -0.3]; md = sml_model(N,[4 4]); d2r = pi/180;
for snr = snrs
  s2 = 10^(-snr/10); fail = 0; better = 0; n = 0; mse = nan(1,ngeo); wp = false(1,ngeo); fg = zeros(1,ngeo);
  for g = 1:ngeo
    rng(1000+g); [ths, als] = random_geometry(N, 10, 20); eta0 = sml_pack(md, ths, als, s2); Y = sml_V(md, eta0); th0 = eta0(1:8);
    sd = sd_sorted(md, sandwich_theta(md, eta0, rhos), th0, T); rng(1e5*(snr+10)+g); E = [];
    t1 = sort(th0(1:4)); t2 = sort(th0(5:8)); wp(g) = min([diff(t1); diff(t2)]) >= 1.5*d2r && min(min(abs(t1 - t2.'))) >= 1*d2r;
    for r = 1:nrun
      X = gen_data(Y, rhos, s2, T); Rh = X*X'/T; [Yh, s2h] = sobi_jd(X, 2); Yh = match_cols(Yh, Y);
      eta = final_chain(md, Yh, s2h, Rh, T); hs = sml_scoring(md, eta0, Rh); d = T*(sml_loglik(md, eta, Rh) - sml_loglik(md, hs, Rh));
      n = n + 1; fail = fail + (d < -10); better = better + (d > 10); fg(g) = fg(g) + (d < -10);
      if d >= -10, E = [E, err_sorted(md, eta, th0)./sd]; end
    end
    if size(E,2) >= 3, mse(g) = mean(10*log10(mean(E.^2,2))); end
  end
  fprintf('SNR %2d dB: failure %.1f%% | better than truth-started SML %.1f%% | MSE/SML-theory median %+.2f dB, 90%% %+.2f dB | well posed (%d geom.): failure %.1f%%\n', ...
    snr, 100*fail/n, 100*better/n, median_(mse), prctile_(mse(~isnan(mse)), 90), sum(wp), 100*sum(fg(wp))/(sum(wp)*nrun));
end
