function ll = sml_loglik(md, eta, Rh)
% iid-SML log-likelihood per snapshot; Cholesky based, rejects numerically indefinite or ill-conditioned R
ll = -inf; if eta(md.is2) <= 0, return; end
V = sml_V(md, eta); R = V*V' + eta(md.is2)*eye(md.N); R = (R+R')/2;
[L, flag] = chol(R, 'lower'); if flag ~= 0, return; end
d = real(diag(L)); if min(d) <= 0 || max(d)/min(d) > 1e6, return; end
Z = L\Rh; W = L\Z'; ll = -2*sum(log(d)) - real(trace(W));
end
