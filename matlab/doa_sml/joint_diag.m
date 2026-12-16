function V = joint_diag(Ms, sweeps, thr)
% Cardoso-Souloumiac joint diagonalization of Hermitian K x K matrices (cell array)
if nargin < 2, sweeps = 100; end
if nargin < 3, thr = 1e-12; end
K = size(Ms{1},1); nm = numel(Ms); A = cat(2, Ms{:}); V = eye(K);
for sw = 1:sweeps
  moved = false;
  for p = 1:K-1
    for q = p+1:K
      ip = p:K:K*nm; iq = q:K:K*nm;
      g = [A(p,ip) - A(q,iq); A(p,iq) + A(q,ip); 1j*(A(q,ip) - A(p,iq))];
      [vv, ww] = eig(real(g*g')); [~, im] = max(diag(ww)); ang = vv(:,im);
      if ang(1) < 0, ang = -ang; end
      c = sqrt(0.5 + ang(1)/2); s = 0.5*(ang(2) - 1j*ang(3))/c;
      if abs(s) > thr
        moved = true; Gr = [c, -conj(s); s, c];
        for t = 1:nm, cols = [(t-1)*K+p, (t-1)*K+q]; A(:,cols) = A(:,cols)*Gr; end
        A([p q],:) = Gr'*A([p q],:); V(:,[p q]) = V(:,[p q])*Gr;
      end
    end
  end
  if ~moved, break; end
end
end
