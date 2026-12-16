function [eta, info] = final_chain(md, Yh, s2h, Rh, T, rescue, alpha, kappa)
% capture (split multistart) -> SML check over candidate combinations -> LR-triggered rescue
if nargin < 6, rescue = true; end
if nargin < 7, alpha = 1e-3; end
if nargin < 8, kappa = 10; end
K = md.K; N = md.N; cands = cell(1,K);
for k = 1:K
  Yo = Yh(:, setdiff(1:K,k)); cands{k} = capture_cands(Yh(:,k), Yo, md.Ms(k), N);
  if isempty(cands{k}), cands{k} = {pencil_fb(Yh(:,k), md.Ms(k), [])}; end
end
[L, eta] = joint_select(md, Yh, s2h, Rh, cands, 2, kappa, T);
lr = lr_stat(md, eta, Rh, T); info.flag = lr > chi2q(1-alpha, N^2 - md.p); info.rescued = false;
if rescue && info.flag
  ce = cell(1,K);
  for k = 1:K
    Yo = Yh(:, setdiff(1:K,k)); ce{k} = capture_cands(Yh(:,k), Yo, md.Ms(k), N, 5, [0.15 0.3 0.45 0.6 0.8 1.0], [4 5 6 7 9 10 11]);
    if isempty(ce{k}), ce{k} = cands{k}; end
  end
  [L2, e3] = joint_select(md, Yh, s2h, Rh, ce, 2, -Inf, T);
  if 2*T*(L2 - L) > kappa, eta = e3; info.rescued = true; end
end
end
