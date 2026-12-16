function e = err_assign(th, th0)
% errors after the best one-to-one assignment (for baselines without source labels)
P = perms(1:numel(th0)); c = sum(abs(th(P) - th0(:).'), 2); [~, i] = min(c); e = th(P(i,:)) - th0(:);
end
