function s = ar1(rho, T)
% unit-power complex Gaussian AR(1) row vector, 200-sample burn-in
e = (randn(T+200,1) + 1j*randn(T+200,1))/sqrt(2);
s = filter(sqrt(1-rho^2), [1 -rho], e); s = s(201:end).';
end
