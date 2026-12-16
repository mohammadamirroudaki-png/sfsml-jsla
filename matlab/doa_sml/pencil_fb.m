function th = pencil_fb(y, M, L)
% single-snapshot forward-backward matrix pencil (step 3 of Algorithm 1)
y = y(:); N = numel(y); if nargin < 3 || isempty(L), L = floor(N/2); end
H = zeros(2*(N-L), L+1); yb = conj(flipud(y));
for i = 1:N-L, H(i,:) = y(i:i+L).'; H(N-L+i,:) = yb(i:i+L).'; end
[~,~,V] = svd(H); W = conj(V(:,1:M));
z = eig(pinv(W(1:end-1,:))*W(2:end,:));
th = sort(asin(max(min(angle(z)/pi,1),-1)));
end
