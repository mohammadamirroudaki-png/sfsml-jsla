function e = err_sorted(md, eta_or_th, th0)
% angle errors after sorting the paths of every group (labels inside a group are arbitrary)
th = asin(sin(eta_or_th(1:md.D))); e = zeros(md.D,1);
for k = 1:md.K, i = md.ith{k}; e(i) = sort(th(i)) - sort(th0(i)); end
end
