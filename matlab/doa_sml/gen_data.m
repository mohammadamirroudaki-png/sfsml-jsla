function X = gen_data(Y, rhos, s2, T)
[N,K] = size(Y); S = zeros(K,T);
for k = 1:K, S(k,:) = ar1(rhos(k), T); end
X = Y*S + sqrt(s2/2)*(randn(N,T) + 1j*randn(N,T));
end
