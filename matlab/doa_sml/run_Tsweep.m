% Table "T sweep": PDML start (pencil + 8 GN steps), one SML step, converged, truth-started SML (nominal geometry)
if ~exist('nrun','var'), nrun = 400; end
cfg = [10 200; 10 500; 10 1000; 10 2000; 10 4000; 30 500; 30 2000; 40 1000];
N = 16; rhos = [0.7 -0.3]; md = sml_model(N,[4 4]); [ths, als] = scenario(N); rng(3);
for c = 1:size(cfg,1)
  snr = cfg(c,1); T = cfg(c,2); s2 = 10^(-snr/10); eta0 = sml_pack(md, ths, als, s2); Y = sml_V(md, eta0); th0 = eta0(1:8);
  sd = sd_sorted(md, sandwich_theta(md, eta0, rhos), th0, T); E = zeros(8,nrun,4);
  for r = 1:nrun
    X = gen_data(Y, rhos, s2, T); Rh = X*X'/T; [Yh, s2h] = sobi_jd(X, 2); Yh = match_cols(Yh, Y); thc = cell(1,2);
    for k = 1:2, thc{k} = pdml_gn(Yh(:,k), Yh(:,3-k), pencil_fb(Yh(:,k),4,[]), 8); end
    e0 = start_from_angles(md, Yh, s2h, thc); [ec, rc] = sml_scoring(md, e0, Rh, 30, [], 1); hs = sml_scoring(md, eta0, Rh);
    E(:,r,1) = err_sorted(md,e0,th0)./sd; E(:,r,2) = err_sorted(md,rc{1},th0)./sd; E(:,r,3) = err_sorted(md,ec,th0)./sd; E(:,r,4) = err_sorted(md,hs,th0)./sd;
  end
  ok = max(abs(E(:,:,4)),[],1) < 10; m = squeeze(mean(10*log10(mean(E(:,ok,:).^2,2)),1));
  fprintf('SNR %2d T %4d: PDML start %+.2f | one step %+.2f | converged %+.2f | SML(true) %+.2f dB\n', snr, T, m);
end
