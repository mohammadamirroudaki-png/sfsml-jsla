function sd = sd_sorted(md, S, th0, T)
% standard deviations of the angles, reordered like err_sorted (sorted within each group)
v = diag(S)/T; sd = zeros(md.D,1);
for k = 1:md.K, i = md.ith{k}; [~, o] = sort(th0(i)); sd(i) = sqrt(v(i(o))); end
end
