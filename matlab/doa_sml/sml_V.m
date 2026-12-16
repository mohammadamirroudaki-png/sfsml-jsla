function V = sml_V(md, eta)
[ths, als] = sml_unpack(md, eta); V = zeros(md.N, md.K);
for k = 1:md.K, V(:,k) = steer(md.N, ths{k})*als{k}; end
end
