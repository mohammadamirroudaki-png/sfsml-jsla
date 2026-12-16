function [M, es] = select_order(y, Yo, s2h, T, N, K, Mmax, alpha)
% nested residual test for the number of paths of one source
if nargin < 7, Mmax = 6; end
if nargin < 8, alpha = 1e-3; end
gam = 1 + s2h/norm(pperp(Yo)*y)^2; es = inf(1,Mmax);
for M = 1:Mmax
  cc = capture_cands(y, Yo, M, N, 1); if isempty(cc), continue; end
  es(M) = 2*T*pdml_res(y, Yo, cc{1}, N)/(s2h*gam);
  if es(M) < chi2q(1-alpha, 2*(N-M-K+1)), return; end
end
M = Mmax;
end
