function [eta, rec, it] = sml_scoring(md, eta, Rh, maxit, tol, record)
% SML-monopulse (Fisher scoring) iterations with backtracking; stops if backtracking fails
if nargin < 4 || isempty(maxit), maxit = 30; end
if nargin < 5 || isempty(tol), tol = 1e-10; end
if nargin < 6, record = []; end
rec = cell(1, max([record 0])); L = sml_loglik(md, eta, Rh);
for it = 1:maxit
  [s, F] = sml_score_fisher(md, eta, Rh); if rcond(F) < 1e-13, break; end   % degenerate (coincident paths)
  step = F\s; t = 1; ok = false;
  while t > 1e-4
    cand = eta + t*step; Lc = sml_loglik(md, cand, Rh);
    if isfinite(Lc) && Lc >= L - 1e-12*abs(L), ok = true; break; end
    t = t/2;
  end
  if ~ok, break; end
  eta = cand; L = Lc; if any(record == it), rec{it} = eta; end
  if max(abs(t*step(1:md.D))) < tol, break; end
end
for r = record, if isempty(rec{r}), rec{r} = eta; end, end
end
