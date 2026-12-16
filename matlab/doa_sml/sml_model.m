function md = sml_model(N, Ms)
% parameter layout: eta = [theta (D) | per group Re a_k1, (Re,Im) a_k2..a_kM | s2]; phase reference Im a_k1 = 0
md.N = N; md.Ms = Ms(:).'; md.K = numel(Ms); md.D = sum(Ms); o = 0;
md.ith = cell(1,md.K); md.ial = cell(1,md.K);
for k = 1:md.K, md.ith{k} = o + (1:Ms(k)); o = o + Ms(k); end
for k = 1:md.K, md.ial{k} = o + (1:2*Ms(k)-1); o = o + 2*Ms(k) - 1; end
md.is2 = o + 1; md.p = o + 1;
end
