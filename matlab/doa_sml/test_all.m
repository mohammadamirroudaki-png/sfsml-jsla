% test_all.m -- deterministic and smoke tests of the package (MATLAB R2019b+ or GNU Octave 8)
clear; d2r = pi/180; N = 16; md = sml_model(N,[4 4]); rhos = [0.7 -0.3];
[ths, als] = scenario(N); fprintf('--- 1) theory vs paper (worst angle, dB): iid-SML/CRB_X and PDML/CRB_X\n');
for snr = [0 10 20 30]
  s2 = 10^(-snr/10); eta0 = sml_pack(md, ths, als, s2); Y = sml_V(md, eta0);
  S = diag(sandwich_theta(md, eta0, rhos)); C = diag(crb_x(md, eta0, rhos, 256)); pd = [];
  for k = 1:2, Ck = pdml_C(N, ths{k}, als{k}, Y(:,3-k), s2); pd = [pd; diag(Ck)]; end
  fprintf('   SNR %2d dB: %.2f  %.2f   (paper: 2.17/0.51/0.06/0.01 and 4.19/1.49/0.21/0.02)\n', snr, max(10*log10(S./C)), max(10*log10(pd./C)));
end
fprintf('--- 2) noise-free exactness and identities\n');
Y = sml_V(md, sml_pack(md, ths, als, 0.1)); e1 = max(abs(pencil_fb(Y(:,1),4,[]) - sort(ths{1})))/d2r;
e2 = max(abs(sort(pdml_gn(Y(:,1), Y(:,2), ths{1}+0.2*d2r, 8)) - sort(ths{1})))/d2r;
rng(1); X = gen_data(Y, rhos, 0.1, 500); Rh = X*X'/500; eta = sml_pack(md, ths, als, 0.11) + 1e-3*randn(md.p,1);
[s, F] = sml_score_fisher(md, eta, Rh); sb = sml_score_beams(md, eta, Rh); h = 1e-6; sfd = zeros(md.p,1);
for q = 1:md.p, ee = zeros(md.p,1); ee(q) = h; sfd(q) = (sml_loglik(md,eta+ee,Rh) - sml_loglik(md,eta-ee,Rh))/(2*h); end
fprintf('   pencil err %.1e deg | PDML-GN err %.1e deg | score vs beam form %.1e | score vs FD %.1e (rel)\n', e1, e2, max(abs(s-sb))/max(abs(s)), max(abs(s-sfd))/max(abs(s)));
fprintf('--- 3) Algorithm 1 at 20 dB (30 runs): MSE/SML-theory (dB) and failures vs truth-started SML\n');
s2 = 0.01; eta0 = sml_pack(md, ths, als, s2); Y = sml_V(md, eta0); sd = sd_sorted(md, sandwich_theta(md, eta0, rhos), eta0(1:8), 1000);
th0 = eta0(1:8); E1 = []; ES = []; nf = 0; rng(7);
for r = 1:30
  X = gen_data(Y, rhos, s2, 1000); [Yh, s2h, R0] = amuse(X, 2); Yh = match_cols(Yh, Y);
  eta = alg1_core(md, Yh, s2h, R0, 3); hs = sml_scoring(md, eta0, R0);
  E1 = [E1, err_sorted(md, eta, th0)./sd]; ES = [ES, err_sorted(md, hs, th0)./sd];
end
fprintf('   Algorithm 1: %+.2f dB | SML (true start): %+.2f dB\n', 10*log10(mean(E1(:).^2)), 10*log10(mean(ES(:).^2)));
fprintf('--- 4) full chain with order selection, one run at 10 dB\n');
s2 = 0.1; eta0 = sml_pack(md, ths, als, s2); Y = sml_V(md, eta0); rng(3); X = gen_data(Y, rhos, s2, 1000); Rh = X*X'/1000;
[Yh, s2h] = sobi_jd(X, 2); Yh = match_cols(Yh, Y); Mh = [0 0];
for k = 1:2, Mh(k) = select_order(Yh(:,k), Yh(:,3-k), s2h, 1000, N, 2); end
[eta, info] = final_chain(md, Yh, s2h, Rh, 1000); fprintf('   orders %d %d | max error %.3f deg | LR flag %d\n', Mh, max(abs(err_sorted(md, eta, eta0(1:8))))/d2r, info.flag);
f = fbss_esprit(Rh, 8); fprintf('   FB-SS ESPRIT max error %.2f deg (expected large)\n', max(abs(err_assign(f, eta0(1:8))))/d2r);
