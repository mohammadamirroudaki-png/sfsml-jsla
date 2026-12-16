function C = crb_x(md, eta, rhos, nw)
% Whittle CRB (x T) for the angles, nuisance: gains, s2 and AR(1) coefficients (Schur complement)
if nargin < 4, nw = 256; end
[dR, V] = sml_dR(md, eta); N = md.N; K = md.K; p = md.p; s2 = eta(md.is2); P = p + K; J = zeros(P);
src = zeros(1,p-1); for k = 1:K, src([md.ith{k}, md.ial{k}]) = k; end
VV = zeros(N,N,K); for k = 1:K, VV(:,:,k) = V(:,k)*V(:,k)'; end
for om = 2*pi*((0:nw-1)+0.5)/nw - pi
  den = 1 - 2*rhos*cos(om) + rhos.^2; f = (1-rhos.^2)./den;
  df = (-2*rhos.*den - (1-rhos.^2).*(2*rhos - 2*cos(om)))./den.^2;
  S = s2*eye(N); for k = 1:K, S = S + f(k)*VV(:,:,k); end; Si = inv(S); X = zeros(N,N,P);
  for q = 1:p-1, X(:,:,q) = Si*(f(src(q))*dR(:,:,q)); end
  X(:,:,p) = Si; for k = 1:K, X(:,:,p+k) = Si*(df(k)*VV(:,:,k)); end
  J = J + real(reshape(permute(X,[2 1 3]),[],P).'*reshape(X,[],P));
end
C = inv(J/nw); C = C(1:md.D,1:md.D);
end
