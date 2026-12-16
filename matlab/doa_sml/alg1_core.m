function [eta, eta_start] = alg1_core(md, Yh, s2h, R0, nGN, Lpencil)
% steps 3)-6) of Algorithm 1 for given separated signatures Yh
if nargin < 5 || isempty(nGN), nGN = 3; end
if nargin < 6, Lpencil = []; end
K = md.K; thc = cell(1,K);
for k = 1:K
  Yo = Yh(:, setdiff(1:K,k)); t = pencil_fb(Yh(:,k), md.Ms(k), Lpencil);
  if nGN > 0, t = pdml_gn(Yh(:,k), Yo, t, nGN); end
  thc{k} = asin(sin(t));
end
eta_start = start_from_angles(md, Yh, s2h, thc); [~, rc] = sml_scoring(md, eta_start, R0, 1, [], 1); eta = rc{1};
end
