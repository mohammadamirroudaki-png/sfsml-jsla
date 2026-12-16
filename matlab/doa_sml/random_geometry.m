function [ths, als] = random_geometry(N, far_lo, far_hi)
% random geometry of the paper (K=2): cluster pair within +-3 deg (>=1 deg apart), two far paths
d2r = pi/180; K = 2;
while true
  D = 4 + 8*rand; cen = ((0:K-1) - (K-1)/2)*D; ok = true; ths = cell(1,K); als = cell(1,K);
  for k = 1:K
    c = sort(-3 + 6*rand(2,1)); if c(2)-c(1) < 1, ok = false; break; end
    sg = 2*(rand(2,1) > 0.5) - 1; far = (far_lo + (far_hi-far_lo)*rand(2,1)).*sg;
    ths{k} = (cen(k) + [c; far])*d2r;
    a = [1; 0.4 + 0.6*rand(3,1)] .* exp(1j*[0; 2*pi*rand(3,1)]);
    als{k} = a*sqrt(N)/norm(steer(N,ths{k})*a);
  end
  if ok
    allth = sort(cell2mat(ths(:)));
    if min(diff(allth)) > 0.3*d2r, return; end
  end
end
end
