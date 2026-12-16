function [Yh, s2h, R0] = amuse(X, K)
% AMUSE (single lag) with noise-corrected whitening: steps 1)-2) of Algorithm 1
[~,T] = size(X); R0 = X*X'/T; R0 = (R0+R0')/2; R1 = X(:,2:end)*X(:,1:end-1)'/(T-1);
[U,L] = eig(R0); [lam, o] = sort(real(diag(L)),'descend'); U = U(:,o);
s2h = mean(lam(K+1:end)); Us = U(:,1:K); g = sqrt(max(lam(1:K) - s2h, 1e-12));
W = diag(1./g)*Us'; C = W*R1*W'; [V,~] = eig((C+C')/2);
Yh = Us*diag(g)*V;
end
