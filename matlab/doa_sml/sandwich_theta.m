function [S, Fi] = sandwich_theta(md, eta, rhos)
% asymptotic covariance (x T) of iid-SML for AR(1) sources: F^-1 Omega F^-1 (angle block)
[dR, V] = sml_dR(md, eta); N = md.N; p = md.p; R = V*V' + eta(md.is2)*eye(N); Ri = inv(R);
X = zeros(size(dR)); B = X;
for q = 1:p, X(:,:,q) = Ri*dR(:,:,q); B(:,:,q) = X(:,:,q)*Ri; end
F = real(reshape(permute(X,[2 1 3]),[],p).'*reshape(X,[],p)); Om = F;
for k = 1:md.K
  for l = 1:md.K
    r = rhos(k)*rhos(l); c = 2*r/(1-r); a = zeros(p,1); b = zeros(p,1);
    for q = 1:p, a(q) = V(:,l)'*B(:,:,q)*V(:,k); b(q) = V(:,k)'*B(:,:,q)*V(:,l); end
    Om = Om + c*real(a*b.');
  end
end
Fi = inv(F); S = Fi*Om*Fi; S = S(1:md.D,1:md.D); Fi = Fi(1:md.D,1:md.D);
end
