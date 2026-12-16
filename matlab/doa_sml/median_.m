function m = median_(x)
% median ignoring NaN (NaN if empty)
x = x(~isnan(x)); if isempty(x), m = nan; else m = median(x); end
end
