function [Lbest, eta] = joint_select(md, Yh, s2h, Rh, cands, pre_steps, kappa, T)
% "SML check": combine per-source candidates, take pre_steps SML-monopulse steps from each combination;
% keep the first (best-PDML) combination unless another raises 2T*l by more than kappa (kappa = -Inf: plain max)
K = md.K; nc = cellfun(@numel, cands); idx = cell(1,K); rg = arrayfun(@(n) 1:n, nc, 'UniformOutput', false); [idx{:}] = ndgrid(rg{:});
nb = numel(idx{1}); Ls = -inf(nb,1); etas = cell(nb,1);
for b = 1:nb
  thc = cell(1,K); for k = 1:K, thc{k} = cands{k}{idx{k}(b)}; end
  e = start_from_angles(md, Yh, s2h, thc); [~, rc] = sml_scoring(md, e, Rh, pre_steps, [], pre_steps);
  etas{b} = rc{pre_steps}; Ls(b) = sml_loglik(md, etas{b}, Rh);
end
[Lm, ib] = max(Ls);
if isfinite(kappa) && ~(2*T*(Lm - Ls(1)) > kappa), ib = 1; end
Lbest = Ls(ib); eta = etas{ib};
end
