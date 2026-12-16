function [ths, als, s2] = sml_unpack(md, eta)
ths = cell(1,md.K); als = cell(1,md.K);
for k = 1:md.K
  ths{k} = eta(md.ith{k}); r = eta(md.ial{k}); als{k} = [r(1); r(2:2:end) + 1j*r(3:2:end)];
end
s2 = eta(md.is2);
end
