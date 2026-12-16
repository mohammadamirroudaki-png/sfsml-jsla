% Pencil block card: pencil on the SOBI output, pencil after removing the leakage (oracle), PDML from the pencil
if ~exist('nrun','var'), nrun = 200; end
N = 16; T = 1000; rhos = [0.7 -0.3]; md = sml_model(N,[4 4]); [ths, als] = scenario(N); rng(5);
for snr = [0 10 20 30]
  s2 = 10^(-snr/10); eta0 = sml_pack(md, ths, als, s2); Y = sml_V(md, eta0); th0 = eta0(1:8);
  sd = sd_sorted(md, sandwich_theta(md, eta0, rhos), th0, T); E = zeros(8,nrun,3);
  for r = 1:nrun
    X = gen_data(Y, rhos, s2, T); [Yh, s2h] = sobi_jd(X, 2); Yh = match_cols(Yh, Y); t = cell(3,2);
    for k = 1:2
      y = Yh(:,k); b = Y\y; ynl = y - Y(:,3-k)*b(3-k); t{1,k} = pencil_fb(y,4,[]); t{2,k} = pencil_fb(ynl,4,[]); t{3,k} = pdml_gn(y, Yh(:,3-k), t{1,k}, 8);
    end
    for v = 1:3, E(:,r,v) = err_sorted(md, [t{v,1}; t{v,2}], th0)./sd; end
  end
  m = zeros(1,3); for v = 1:3, ok = max(abs(E(:,:,v)),[],1) < 30; m(v) = mean(10*log10(mean(E(:,ok,v).^2,2))); end
  fprintf('SNR %2d dB: pencil %+.1f | pencil, leakage removed (oracle) %+.1f | PDML %+.1f dB\n', snr, m);
end
