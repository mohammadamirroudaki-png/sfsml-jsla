function [dR, V] = sml_dR(md, eta)
% derivatives of R = V V^H + s2 I with respect to all parameters (N x N x p)
[ths, als] = sml_unpack(md, eta); V = sml_V(md, eta); N = md.N; dR = zeros(N,N,md.p);
for k = 1:md.K
  A = steer(N, ths{k}); dA = dsteer(N, ths{k}); idx = md.ial{k}; M = md.Ms(k); DV = zeros(N, 3*M-1); pos = zeros(1,3*M-1);
  for i = 1:M, DV(:,i) = als{k}(i)*dA(:,i); pos(i) = md.ith{k}(i); end
  DV(:,M+1) = A(:,1); pos(M+1) = idx(1);
  for i = 2:M
    DV(:,M+2*i-2) = A(:,i); pos(M+2*i-2) = idx(2*i-2); DV(:,M+2*i-1) = 1j*A(:,i); pos(M+2*i-1) = idx(2*i-1);
  end
  for q = 1:size(DV,2), Mq = DV(:,q)*V(:,k)'; dR(:,:,pos(q)) = Mq + Mq'; end
end
dR(:,:,md.p) = eye(N);
end
