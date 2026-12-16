function Yh = match_cols(Yh, Y)
% order the separated signatures like the true ones (evaluation only)
K = size(Y,2); C = abs(Yh'*Y)./sqrt(sum(abs(Yh).^2,1)).'; perm = zeros(1,K); used = false(1,K);
[~, ord] = sort(-max(C,[],1));
for k = ord
  cand = find(~used); [~, j] = max(C(cand,k)); perm(k) = cand(j); used(cand(j)) = true;
end
Yh = Yh(:,perm);
end
