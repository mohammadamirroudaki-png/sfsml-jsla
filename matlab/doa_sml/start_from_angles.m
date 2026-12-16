function eta = start_from_angles(md, Yh, s2h, thc)
% gains by projected least squares on [A(theta_k), Yhat_-k]; strongest path first (phase reference)
ths = cell(1,md.K); als = cell(1,md.K);
for k = 1:md.K
  Yo = Yh(:, setdiff(1:md.K,k)); t = thc{k}(:); a = [steer(md.N,t), Yo]\Yh(:,k); a = a(1:numel(t));
  [~, o] = sort(-abs(a)); ths{k} = t(o); als{k} = a(o);
end
eta = sml_pack(md, ths, als, s2h);
end
