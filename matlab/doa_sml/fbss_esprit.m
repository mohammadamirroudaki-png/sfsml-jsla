function th = fbss_esprit(Rh, D, Ls)
% baseline: forward-backward spatial smoothing + LS-ESPRIT
N = size(Rh,1); if nargin < 3, Ls = 10; end
ns = N - Ls + 1; Rf = zeros(Ls); for i = 1:ns, Rf = Rf + Rh(i:i+Ls-1, i:i+Ls-1); end; Rf = Rf/ns;
J = fliplr(eye(Ls)); Rfb = (Rf + J*conj(Rf)*J)/2; [U, L] = eig((Rfb+Rfb')/2); [~, o] = sort(real(diag(L)),'descend');
Es = U(:, o(1:D)); z = eig(pinv(Es(1:end-1,:))*Es(2:end,:)); th = asin(max(min(angle(z)/pi,1),-1));
end
