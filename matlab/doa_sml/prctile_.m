function q = prctile_(x, p)
% percentile without toolboxes (linear interpolation)
x = sort(x(:)); n = numel(x); if n == 0, q = nan; return; end
r = 1 + (n-1)*p/100; i = floor(r); f = r - i; if i >= n, q = x(n); else q = x(i) + f*(x(i+1) - x(i)); end
end
