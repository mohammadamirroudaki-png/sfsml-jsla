function eta = sml_pack(md, ths, als, s2)
eta = zeros(md.p,1);
for k = 1:md.K
  a = als{k}(:)*exp(-1j*angle(als{k}(1))); eta(md.ith{k}) = ths{k}(:);
  t = [real(a(2:end)).'; imag(a(2:end)).']; eta(md.ial{k}) = [real(a(1)); t(:)];
end
eta(md.is2) = s2;
end
