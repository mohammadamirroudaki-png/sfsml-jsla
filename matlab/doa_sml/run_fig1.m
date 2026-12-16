% Fig. 1: MSE vs SNR, nominal geometry, full chain with estimated path counts, baselines and bounds
if ~exist('nrun','var'), nrun = 120; end
if ~exist('snrs','var'), snrs = [-5 0 5 10 15 20 25 30]; end
N = 16; T = 1000; rhos = [0.7 -0.3]; md = sml_model(N,[4 4]); [ths, als] = scenario(N); d2r = pi/180; rng(2);
th_ = zeros(3,numel(snrs)); mc = nan(4,numel(snrs)); ordok = zeros(1,numel(snrs));
for is = 1:numel(snrs)
  s2 = 10^(-snrs(is)/10); eta0 = sml_pack(md, ths, als, s2); Y = sml_V(md, eta0); th0 = eta0(1:8);
  th_(1,is) = mean(diag(crb_x(md, eta0, rhos)))/T/d2r^2; th_(2,is) = mean(diag(sandwich_theta(md, eta0, rhos)))/T/d2r^2;
  pd = 0; for k = 1:2, pd = pd + sum(diag(pdml_C(N, ths{k}, als{k}, Y(:,3-k), s2))); end; th_(3,is) = pd/8/T/d2r^2;
  e = {[],[],[],[]};
  for r = 1:nrun
    X = gen_data(Y, rhos, s2, T); Rh = X*X'/T; [Yh, s2h] = sobi_jd(X, 2); Yh = match_cols(Yh, Y);
    Mh = [select_order(Yh(:,1), Yh(:,2), s2h, T, N, 2), select_order(Yh(:,2), Yh(:,1), s2h, T, N, 2)];
    hs = sml_scoring(md, eta0, Rh); e{2} = [e{2}, err_sorted(md, hs, th0)];
    pb = [pencil_fb(Yh(:,1),4,[]); pencil_fb(Yh(:,2),4,[])]; e{3} = [e{3}, err_sorted(md, pb, th0)];
    e{4} = [e{4}, err_assign(fbss_esprit(Rh, 8), th0)];
    if isequal(Mh, [4 4]), ordok(is) = ordok(is) + 1; eta = final_chain(md, Yh, s2h, Rh, T); e{1} = [e{1}, err_sorted(md, eta, th0)]; end
  end
  for m = 1:4, mc(m,is) = mean(e{m}(:).^2)/d2r^2; end
  fprintf('SNR %3d dB: order correct %5.1f%% | MSE/SML-theory (dB): proposed %+.2f, SML(true) %+.2f, SOBI+pencil %+.1f, FB-SS ESPRIT %+.1f\n', ...
    snrs(is), 100*ordok(is)/nrun, 10*log10(mc(:,is)/th_(2,is)));
end
try
figure('visible','off'); semilogy(snrs, th_(1,:), 'k-', snrs, th_(2,:), 'k--', snrs, th_(3,:), 'k:', snrs, mc(1,:), 'bo', snrs, mc(2,:), 'g+', snrs, mc(3,:), 'rs', snrs, mc(4,:), 'm^');
grid on; xlabel('SNR (dB)'); ylabel('MSE (deg^2), mean over paths');
legend('CRB_X','SML (theory)','PDML (theory)','proposed','SML (true start)','SOBI+pencil','FB-SS ESPRIT','Location','southwest');
print('-dpng', 'fig_mse_snr.png');
catch err
  fprintf('plot skipped: %s\n', err.message);
end
