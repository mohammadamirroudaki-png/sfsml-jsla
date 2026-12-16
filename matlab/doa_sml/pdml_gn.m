function th = pdml_gn(y, Yo, th, steps)
% Gauss-Newton on the PDML criterion with the Kaufman Jacobian and step halving (step 4 of Algorithm 1)
N = numel(y); th = th(:); M = numel(th);
for it = 1:steps
  Q = [steer(N,th), Yo]; beta = Q\y; beta = beta(1:M); P = pperp(Q); r = P*y;
  Jm = -(P*(dsteer(N,th).*beta.'));
  step = -([real(Jm); imag(Jm)] \ [real(r); imag(r)]);
  V0 = norm(r)^2; t = 1;
  while t > 1e-3 && pdml_res(y,Yo,th+t*step,N) > V0, t = t/2; end
  if pdml_res(y,Yo,th+t*step,N) <= V0, th = th + t*step; end
end
end
