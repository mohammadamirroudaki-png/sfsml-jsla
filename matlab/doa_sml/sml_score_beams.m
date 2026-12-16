function s = sml_score_beams(md, eta, Rh)
% the same score written as adaptive sum/difference beams (Lemma: monopulse form)
[ths, als] = sml_unpack(md, eta); V = sml_V(md, eta); N = md.N;
R = V*V' + eta(md.is2)*eye(N); Ri = inv(R); W = Ri*V; s = zeros(md.p,1);
for k = 1:md.K
  A = steer(N,ths{k}); dA = dsteer(N,ths{k}); idx = md.ial{k}; M = md.Ms(k);
  for i = 1:M, d = Ri*(als{k}(i)*dA(:,i)); s(md.ith{k}(i)) = 2*real(d'*(Rh-R)*W(:,k)); end
  d = Ri*A(:,1); s(idx(1)) = 2*real(d'*(Rh-R)*W(:,k));
  for i = 2:M
    d = Ri*A(:,i); s(idx(2*i-2)) = 2*real(d'*(Rh-R)*W(:,k)); d = Ri*(1j*A(:,i)); s(idx(2*i-1)) = 2*real(d'*(Rh-R)*W(:,k));
  end
end
s(md.is2) = real(trace(Ri*(Rh-R)*Ri));
end
