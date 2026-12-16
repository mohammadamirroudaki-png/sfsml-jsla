function [s, F] = sml_score_fisher(md, eta, Rh)
% score s_p = tr(R^-1 dR_p R^-1 (Rh - R)) and iid Fisher F_pq = tr(R^-1 dR_p R^-1 dR_q)
[dR, V] = sml_dR(md, eta); R = V*V' + eta(md.is2)*eye(md.N); Ri = inv(R); E = Ri*(Rh - R)*Ri;
p = md.p; s = zeros(p,1); B = zeros(size(dR));
for q = 1:p, s(q) = real(sum(sum(dR(:,:,q).'.*E))); B(:,:,q) = Ri*dR(:,:,q); end
Bm = reshape(B, [], p); Bt = reshape(permute(B,[2 1 3]), [], p); F = real(Bt.'*Bm); F = (F+F.')/2;
end
