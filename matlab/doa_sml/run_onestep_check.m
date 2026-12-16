% Uniform one-step check: scaled start error and scaled one-step remainder, PDML start vs pencil start
if ~exist('nrun','var'), nrun = 60; end
N = 16; T = 1000; rhos = [0.7 -0.3]; md = sml_model(N,[4 4]); [ths, als] = scenario(N); rng(4);
for snr = 10:10:50
  s2 = 10^(-snr/10); eta0 = sml_pack(md, ths, als, s2); Y = sml_V(md, eta0); r1 = zeros(2,nrun); r0 = r1;
  for r = 1:nrun
    X = gen_data(Y, rhos, s2, T); Rh = X*X'/T; [Yh, s2h] = sobi_jd(X, 2); Yh = match_cols(Yh, Y); eh = sml_scoring(md, eta0, Rh, 50, 1e-12);
    for v = 1:2
      thc = cell(1,2); for k = 1:2, t = pencil_fb(Yh(:,k),4,[]); if v == 1, t = pdml_gn(Yh(:,k), Yh(:,3-k), t, 8); end; thc{k} = t; end
      e0 = start_from_angles(md, Yh, s2h, thc); [~, rc] = sml_scoring(md, e0, Rh, 1, [], 1);
      r0(v,r) = sqrt(T)*max(abs(err_sorted(md,e0,eh(1:8)) ))/sqrt(s2); r1(v,r) = sqrt(T)*max(abs(err_sorted(md,rc{1},eh(1:8))))/sqrt(s2);
    end
  end
  fprintf('SNR %2d dB: scaled start error median PDML %.2f | pencil %.2f ; scaled one-step remainder median PDML %.4f | pencil %.3f\n', snr, median(r0(1,:)), median(r0(2,:)), median(r1(1,:)), median(r1(2,:)));
end
