function P = pperp(Q, tol)
% orthogonal projector onto the complement of range(Q) (rank-revealing on normalized columns)
if nargin < 2, tol = 1e-10; end
N = size(Q,1); if isempty(Q), P = eye(N); return; end
Qn = Q ./ max(sqrt(sum(abs(Q).^2,1)), 1e-300);
[U,S,~] = svd(Qn,'econ'); s = diag(S); U = U(:, s > tol); P = eye(N) - U*U';
end
