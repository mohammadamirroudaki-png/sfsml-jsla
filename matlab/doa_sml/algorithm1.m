function [eta, eta_start] = algorithm1(X, K, Ms, nGN, Lpencil)
% Algorithm 1 of the paper (explicit, no search): AMUSE -> FB pencil per source -> nGN PDML-GN steps
% -> projected-LS gains -> one SML-monopulse step. Source order = AMUSE order.
if nargin < 4 || isempty(nGN), nGN = 3; end
if nargin < 5, Lpencil = []; end
[Yh, s2h, R0] = amuse(X, K); md = sml_model(size(X,1), Ms); [eta, eta_start] = alg1_core(md, Yh, s2h, R0, nGN, Lpencil);
end
