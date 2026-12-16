function [Yh, s2h, R0] = sobi_jd(X, K, lags)
% SOBI with noise-corrected whitening; columns of Yh estimate the source signatures y_k
if nargin < 3, lags = 1:5; end
[~,T] = size(X); R0 = X*X'/T; R0 = (R0+R0')/2;
[U,L] = eig(R0); [lam, o] = sort(real(diag(L)),'descend'); U = U(:,o);
s2h = mean(lam(K+1:end)); Us = U(:,1:K); g = sqrt(max(lam(1:K) - s2h, 1e-12));
Z = diag(1./g)*Us'*X; Ms = cell(1,numel(lags));
for i = 1:numel(lags)
  tau = lags(i); R = Z(:,tau+1:end)*Z(:,1:end-tau)'/(T-tau); Ms{i} = (R+R')/2;
end
Yh = Us*diag(g)*joint_diag(Ms);
end
