function [C, gam] = pdml_C(N, th, al, Yother, s2)
% asymptotic covariance (x T) of PDML for one group (Theorem pdml-asy)
A = steer(N,th); Dd = dsteer(N,th).*al(:).'; y = A*al(:);
H = real(Dd'*pperp([A, Yother])*Dd); gam = 1 + s2/norm(pperp(Yother)*y)^2;
C = s2*gam/2*inv(H);
end
