function q = chi2q(p, nu)
% chi-square quantile without toolboxes
q = 2*gammaincinv(p, nu/2);
end
