% Table "Algorithm 1": one SML-monopulse step after nGN PDML steps (nominal geometry, T=1000)
if ~exist('nrun','var'), nrun = 150; end
N = 16; T = 1000; rhos = [0.7 -0.3]; md = sml_model(N,[4 4]); [ths, als] = scenario(N); rng(1);
fprintf('Algorithm 1, %d runs: MSE relative to the SML theory (dB, mean over paths) and failures\n', nrun);
for snr = [0 10 20 30]
  s2 = 10^(-snr/10); eta0 = sml_pack(md, ths, als, s2); Y = sml_V(md, eta0); th0 = eta0(1:8);
  sd = sd_sorted(md, sandwich_theta(md, eta0, rhos), th0, T); E = zeros(8,nrun,4); ES = zeros(8,nrun); nf = zeros(1,4);
  for r = 1:nrun
    X = gen_data(Y, rhos, s2, T); [Yh, s2h, R0] = amuse(X, 2); Yh = match_cols(Yh, Y); hs = sml_scoring(md, eta0, R0);
    ES(:,r) = err_sorted(md, hs, th0)./sd; Ls = sml_loglik(md, hs, R0);
    for n = 0:3
      eta = alg1_core(md, Yh, s2h, R0, n); E(:,r,n+1) = err_sorted(md, eta, th0)./sd;
      nf(n+1) = nf(n+1) + (T*(sml_loglik(md, eta, R0) - Ls) < -10);
    end
  end
  fprintf('SNR %2d dB: SML(true start) %+.2f |', snr, mean(10*log10(mean(ES.^2,2))));
  for n = 0:3, fprintf(' nGN=%d %+.2f (%d)', n, mean(10*log10(mean(E(:,:,n+1).^2,2))), nf(n+1)); end; fprintf('\n');
end
