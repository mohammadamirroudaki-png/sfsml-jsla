function [ths, als] = scenario(N)
% nominal geometry of the paper: clusters at -3 and +3 deg, paths at -2,+2,-12,+14 deg from the center
d2r = pi/180; offs = [-2 2 -12 14];
a{1} = [1, 0.9*exp(1j), 0.6*exp(-0.8j), 0.5*exp(2.2j)].';
a{2} = [1, 0.85*exp(-1.3j), 0.55*exp(0.5j), 0.45*exp(-2j)].';
c = [-3 3]; ths = cell(1,2); als = cell(1,2);
for k = 1:2
  ths{k} = (c(k) + offs(:))*d2r; y = steer(N,ths{k})*a{k}; als{k} = a{k}*sqrt(N)/norm(y);
end
end
