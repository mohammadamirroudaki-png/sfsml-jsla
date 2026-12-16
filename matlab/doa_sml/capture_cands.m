function C = capture_cands(y, Yo, M, N, L, ds, pencils, steps)
% capture stage: pencil + split / re-split starts, each refined by PDML-GN; best L distinct candidates
% (coincident-path fits are rejected, angles wrapped to [-90,90] deg); C is a cell of sorted angle vectors
if nargin < 5 || isempty(L), L = 3; end
if nargin < 6 || isempty(ds), ds = [0.3 0.6]; end
if nargin < 7 || isempty(pencils), pencils = []; end
if nargin < 8 || isempty(steps), steps = 8; end
y = y(:); t_list = {pencil_fb(y, M, [])};
for Lp = pencils, if M < Lp && Lp < N-M, t_list{end+1} = pencil_fb(y, M, Lp); end, end
sols = {}; res = [];
for it = 1:numel(t_list)
  t0 = t_list{it}; u0 = sin(t0); al = abs([steer(N,t0), Yo]\y); al = al(1:M); starts = {t0};
  if M >= 2
    for i = 1:M
      [~, o] = sort(al); o = o(o ~= i); j = o(1); keep = setdiff(1:M, [i j]);
      for d = ds, starts{end+1} = asin(max(min([u0(keep); u0(i)-d/N; u0(i)+d/N],1),-1)); end
    end
  end
  for i = 1:M
    for j = i+1:M
      if abs(u0(i)-u0(j)) < (1.5 + 0.5*~isempty(pencils))/N
        uc = (u0(i)+u0(j))/2;
        for d = ds, u = u0; u(i) = uc - d/N; u(j) = uc + d/N; starts{end+1} = asin(max(min(u,1),-1)); end
      end
    end
  end
  for s = 1:numel(starts)
    g = sort(asin(sin(pdml_gn(y, Yo, starts{s}, steps))));
    if numel(g) > 1 && min(diff(sin(g))) < 0.05/N, continue; end
    r = pdml_res(y, Yo, g, N); new = true;
    for q = 1:numel(sols), if max(abs(g - sols{q})) <= 1e-3, new = false; break; end, end
    if new, sols{end+1} = g; res(end+1) = r; end
  end
end
[~, o] = sort(res); C = sols(o(1:min(L, numel(o))));
end
